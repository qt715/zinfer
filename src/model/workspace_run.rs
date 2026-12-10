        let omega = opts.loop_cd_omega.unwrap_or(ws.loop_cd_omega);
        if executed >= 2 && omega != 0.0 {
            // The preview exits are selected before contrast, and pass-1-only
            // tokens bypass the operation even in a mixed adaptive batch.
            let syndrome = if adaptive { ws.syndrome0.as_ptr() } else { ptr::null() };
            k!(zf_workspace_contrast(res, ws.p0.as_ptr(), syndrome, opts.tau_p1, omega, t as i32, hc as i32, d as i32, st));
        }