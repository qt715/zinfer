use std::{path::Path, process::Command};
use zinfer::cuda::{ffi, runtime::{Cublas, DeviceBuffer, Stream, select_device, kcheck}};
use zinfer::model::{arch::ArchConfig, workspace::{WorkspaceSidecar, WorkspaceWeights}};

#[test]
fn rapidmlx_v3_workspace_matches_pytorch() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("hua35b");
    let reference = root.join("runs/qwen4_35b/rapidmlx_analysis");
    let python = root.join(".venv/bin/python");
    if !reference.join("loop_sidecar.safetensors").exists() || !python.exists() {
        eprintln!("external RapidMLX sidecar or reference PyTorch environment unavailable");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let golden = dir.path().join("golden.bin");
    let status = Command::new(python).env("CUDA_VISIBLE_DEVICES", "0").arg("-c").arg(r#"
import ast, importlib.util, pathlib, sys, torch
from safetensors.torch import load_file
p=pathlib.Path(sys.argv[1]); torch.set_num_threads(2)
spec=importlib.util.spec_from_file_location('ref',p/'vllm_looped_qwen4_exp__layers.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
node=next(n for n in ast.parse((p/'vllm_looped_qwen4_exp__modeling_looped_qwen4_exp.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='_hc_syndrome_l27')
ns={'torch':torch}; exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),ns)
raw=load_file(str(p/'loop_sidecar.safetensors'))
h=torch.arange(2*8192,dtype=torch.int64)
a=((h*13%503-251).float()/128).reshape(2,8192)
s=((h*17%499-249).float()/128).reshape(2,8192)
x=((h*19%491-245).float()/128).reshape(2,8192)
with open(sys.argv[2],'wb') as f, torch.no_grad():
 def emit(y): f.write(y.contiguous().numpy().tobytes())
 emit(ns['_hc_syndrome_l27'](s))
 for pidx,ridx in [(0,0),(0,1),(1,0)]:
  entry=m.PreFoldedFourStreamEntry(4,2048,128)
  entry.load_from_ckpt(raw,p_idx=pidx,rem_idx=ridx,per_pass=True,max_trained_slot=1,delta_rms_match=True)
  emit(entry(a,s))
  for layer in [15,19,23,27]:
   mix=m.PreFoldedGroupedCrossPassMixer(4,2048,128)
   mix.load_from_ckpt(raw,layer_idx=layer,p_idx=pidx,rem_idx=ridx,per_pass=True,max_trained_slot=1,delta_rms_match=True)
   emit(mix(x,s))
"#).arg(&reference).arg(&golden).status().unwrap();
    assert!(status.success());
    let raw = std::fs::read(golden).unwrap();
    let golden: Vec<_> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    select_device(0, None).unwrap();
    let stream = Stream::new().unwrap();
    let blas = Cublas::new(&stream).unwrap();
    let arch = ArchConfig::hua35b();
    let sidecar = WorkspaceSidecar::open(&reference, &arch).unwrap();
    let weights = WorkspaceWeights::load(&sidecar).unwrap();
    let n = arch.hc_dim()*2;
    let input = |mul, modulus, center| (0..n).map(|i| ((i*mul%modulus) as i64-center) as f32/128.).collect::<Vec<_>>();
    let a = DeviceBuffer::from_slice(&input(13,503,251)).unwrap();
    let s = DeviceBuffer::from_slice(&input(17,499,249)).unwrap();
    let x = input(19,491,245);
    let out = DeviceBuffer::alloc(n*4).unwrap();
    let scratch = weights.scratch(2,&arch).unwrap();
    let mut cursor = 0;
    let mut compare = |size, label: &str| {
        stream.synchronize().unwrap();
        let mut got = vec![0f32;size];
        out.copy_to_host_sync(0,&mut got).unwrap();
        let expected = &golden[cursor..cursor+size];
        let diff = got.iter().zip(expected).map(|(a,b)| (a-b).abs()).fold(0f32,f32::max);
        assert!(got.iter().all(|v| v.is_finite()) && diff < 1e-3,"{label}: max |diff|={diff}");
        eprintln!("{label}: max |diff|={diff}");
        cursor += size;
    };
    kcheck(unsafe { ffi::zf_workspace_syndrome(s.as_ptr(),2,4,2048,out.as_ptr(),stream.raw()) },"syndrome").unwrap();
    compare(2,"syndrome");
    for (pass,total) in [(1,2),(1,3),(2,3)] {
        weights.entry(&arch,&stream,&blas,&scratch,out.as_ptr(),a.as_ptr(),s.as_ptr(),2,pass,total).unwrap();
        compare(n,"entry");
        for layer in [15,19,23,27] {
            out.copy_from_host_sync(0,&x).unwrap();
            weights.mix(&arch,&stream,&blas,&scratch,layer,out.as_ptr(),s.as_ptr(),2,pass,total).unwrap();
            compare(n,"mixer");
        }
    }
    assert_eq!(cursor,golden.len());
}

#[test]
fn dynamic_workspace_halt_skips_entire_passes() {
    use zinfer::model::{arch::{HaltMode, LoopMode, QuantRecipe}, bundle::{Bundle, synthetic}, engine::{Engine, EngineConfig, KvDtype}};
    use zinfer::scheduler::{batcher::{StepSeq, StepOptions}, pool::PoolBackend};
    select_device(0,None).unwrap();
    let bundle_dir = tempfile::tempdir().unwrap();
    let sidecar_dir = tempfile::tempdir().unwrap();
    let arch = synthetic::tiny_arch();
    synthetic::write_bundle(bundle_dir.path(),&arch,None,QuantRecipe::W4G128,9).unwrap();
    synthetic::write_workspace_sidecar(sidecar_dir.path(),&arch,2..6,11).unwrap();
    let sidecar = sidecar_dir.path().join("loop_sidecar.safetensors");
    assert!(Bundle::open(bundle_dir.path()).unwrap().loop_cfg.is_none());
    let bundle = Bundle::open_with_sidecar(bundle_dir.path(),Some(&sidecar)).unwrap();
    assert_eq!(bundle.loop_cfg.as_ref().unwrap().mode,LoopMode::GatedWorkspace);
    assert!(Bundle::open_with_sidecar(bundle_dir.path(),Some(sidecar_dir.path())).unwrap().workspace.is_some());
    let cfg = EngineConfig { max_seqs:1, max_seq_len:64,max_tokens:64,max_logit_rows:64,
        kv_pool_tokens:64,kv_dtype:KvDtype::SealKv3,gpu_ckpts:1,cpu_ckpts:0,
        spec_snapshots:false,cuda_graphs:true,..Default::default() };
    let mut engine = Engine::load(&bundle,cfg).unwrap();
    engine.set_block_table(0,0,&[7,2,9,1]).unwrap();
    let mut run = |opts: StepOptions| {
        engine.zero_recurrent(0).unwrap();
        let p = [1,2,3,4,5,6,7];
        let out = engine.forward_seqs(&[StepSeq {slot:0,tokens:&p,start_pos:0,prev:&[],all_logits:false}],&opts).unwrap();
        assert!(engine.logits_to_host().unwrap().iter().all(|x| x.is_finite()));
        let first = engine.logits_to_host().unwrap();
        let next = engine.forward_seqs(&[StepSeq {slot:0,tokens:&[9],start_pos:p.len(),prev:&p,all_logits:false}],&opts).unwrap();
        (first,engine.logits_to_host().unwrap(),out.pass_counts[0],next.pass_counts[0])
    };
    let base = run(StepOptions::default());
    let skip = run(StepOptions{num_loops:3,halt_mode:HaltMode::Syndrome,tau_p1:5.,tau_p2:-1.,..Default::default()});
    assert_eq!(base,skip);
    assert_eq!(skip.2,[7,0,0]); assert_eq!(skip.3,[1,0,0]);
    let two = run(StepOptions{num_loops:3,halt_mode:HaltMode::Syndrome,tau_p1:-1.,tau_p2:5.,..Default::default()});
    assert_eq!(two.2,[0,7,0]); assert_eq!(two.3,[0,1,0]);
    let three = run(StepOptions{num_loops:3,halt_mode:HaltMode::Syndrome,tau_p1:-1.,tau_p2:-1.,..Default::default()});
    assert_eq!(three.2,[0,0,7]); assert_eq!(three.3,[0,0,1]);
    assert_ne!(three.0,base.0);
    assert_ne!(three.1,two.1);
    let contrast_opts = StepOptions { num_loops:3, halt_mode:HaltMode::Syndrome, tau_p1:-1., tau_p2:-1., loop_cd_omega:Some(0.25) };
    assert_eq!(three, run(StepOptions { loop_cd_omega:Some(0.), ..contrast_opts }));
    let contrast = run(contrast_opts);
    assert_ne!(three.0, contrast.0);
    assert_ne!(three.1, contrast.1);
    assert_eq!((three.2,three.3),(contrast.2,contrast.3));
    for file in ["loop_sidecar.safetensors","loop_sidecar.json"] {
        std::fs::copy(sidecar_dir.path().join(file),bundle_dir.path().join(file)).unwrap();
    }
    assert!(Bundle::open(bundle_dir.path()).unwrap().workspace.is_some());
}

#[test]
fn workspace_contrast_preserves_each_stream_rms() {
    select_device(0,None).unwrap();
    let stream = Stream::new().unwrap();
    let d = 128;
    let n = 2*4*d;
    let x: Vec<f32> = (0..n).map(|i| ((i*13 % 503) as f32 - 251.) / 128.).collect();
    let p0: Vec<f32> = (0..n).map(|i| ((i*17 % 499) as f32 - 249.) / 128.).collect();
    let reference = DeviceBuffer::from_slice(&p0).unwrap();
    let result = DeviceBuffer::from_slice(&x).unwrap();
    let mut got = vec![0f32;n];
    for omega in [0.,0.25] {
        kcheck(unsafe { ffi::zf_workspace_contrast(result.as_ptr(),reference.as_ptr(),std::ptr::null(),0.,omega,2,4,d as i32,stream.raw()) },"contrast").unwrap();
        stream.synchronize().unwrap();
        result.copy_to_host_sync(0,&mut got).unwrap();
        if omega == 0. {
            assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),x.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            continue;
        }
        assert_ne!(got,x);
        for ((before,early),after) in x.chunks_exact(d).zip(p0.chunks_exact(d)).zip(got.chunks_exact(d)) {
            let norm = |v: &[f32]| v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
            let target: Vec<f32> = before.iter().zip(early).map(|(&a,&b)| a + omega*(a-b)).collect();
            assert!((norm(before)-norm(after)).abs() < 1e-5 * norm(before));
            let ratio = norm(before)/norm(&target);
            assert!(target.iter().zip(after).all(|(&a,&b)| (a as f64*ratio-b as f64).abs()<1e-5));
        }
    }
}
