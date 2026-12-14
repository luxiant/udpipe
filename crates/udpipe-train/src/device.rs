//! Device selection and internal `candle-core` isolation helpers.
//!
//! Translates public [`TrainDevice`] configurations into internal
//! `candle_core::Device` handles and maps `candle_core::Error` values into
//! [`UdpipeError`] so no `candle_core` types leak across the public API boundary.

// DD:DQ-14 — Mark public device selection enum #[non_exhaustive] and isolate external crate types.
// DD:DQ-56 — Implement TrainDevice (Cpu/Cuda/Metal/Auto) with explicit GPU error rejection and candle-core isolation.
// DD:DQ-57 — Provide overflow-free candle-core activation and log-softmax helpers without candle-nn.
// DD:F-1 — Reject unavailable or uncompiled explicit GPU devices without silent fallback.
// DD:F-2 — Keep candle_core types and errors strictly crate-private behind UdpipeError.

use candle_core::{Device, Tensor};
use udpipe_resf_infra::{UdpipeError, UdpipeResult};

/// Execution device selector for training workloads.
///
/// Explicit GPU selections ([`Self::Cuda`] and [`Self::Metal`]) fail with
/// [`UdpipeError::Config`] when the corresponding Cargo feature is disabled or
/// the device cannot be initialized; only [`Self::Auto`] falls back to CPU.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrainDevice {
    /// Execute training on the host CPU.
    #[default]
    Cpu,
    /// Execute training on the CUDA device with the given ordinal (`0`-based).
    Cuda(usize),
    /// Execute training on the Apple Metal device with the given ordinal (`0`-based).
    Metal(usize),
    /// Automatically select CUDA(0) if available, then Metal(0) if available, otherwise CPU.
    Auto,
}

impl TrainDevice {
    /// Returns `true` if `udpipe-resf-train` was compiled with the `cuda` feature enabled.
    #[must_use]
    pub const fn is_cuda_compiled() -> bool {
        cfg!(feature = "cuda")
    }

    /// Returns `true` if `udpipe-resf-train` was compiled with the `metal` feature enabled.
    #[must_use]
    pub const fn is_metal_compiled() -> bool {
        cfg!(feature = "metal")
    }

    /// Returns `true` if any GPU backend feature (`cuda` or `metal`) was compiled in.
    #[must_use]
    pub const fn is_gpu_compiled() -> bool {
        Self::is_cuda_compiled() || Self::is_metal_compiled()
    }

    /// Resolves this device configuration and returns a stable human-readable description
    /// (`"cpu"`, `"cuda:<id>"`, or `"metal:<id>"`).
    pub fn resolved_description(&self) -> UdpipeResult<String> {
        let resolved = self.resolve()?;
        Ok(match resolved {
            Device::Cpu => "cpu".to_string(),
            Device::Cuda(_) => {
                let id = match self {
                    Self::Cuda(id) => *id,
                    _ => 0,
                };
                format!("cuda:{id}")
            }
            Device::Metal(_) => {
                let id = match self {
                    Self::Metal(id) => *id,
                    _ => 0,
                };
                format!("metal:{id}")
            }
        })
    }

    /// Resolves this public device selector into an internal `candle_core::Device`.
    pub(crate) fn resolve(&self) -> UdpipeResult<Device> {
        match *self {
            Self::Cpu => Ok(Device::Cpu),
            Self::Cuda(id) => {
                if !candle_core::utils::cuda_is_available() {
                    return Err(UdpipeError::Config(format!(
                        "CUDA device {id} requested, but udpipe-resf-train was compiled without the 'cuda' feature"
                    )));
                }
                Device::new_cuda(id).map_err(|err| {
                    UdpipeError::Config(format!("failed to initialize CUDA device {id}: {err}"))
                })
            }
            Self::Metal(id) => {
                if !candle_core::utils::metal_is_available() {
                    return Err(UdpipeError::Config(format!(
                        "Metal device {id} requested, but udpipe-resf-train was compiled without the 'metal' feature"
                    )));
                }
                Device::new_metal(id).map_err(|err| {
                    UdpipeError::Config(format!("failed to initialize Metal device {id}: {err}"))
                })
            }
            Self::Auto => {
                if candle_core::utils::cuda_is_available()
                    && let Ok(dev) = Device::new_cuda(0)
                {
                    return Ok(dev);
                }
                if candle_core::utils::metal_is_available()
                    && let Ok(dev) = Device::new_metal(0)
                {
                    return Ok(dev);
                }
                Ok(Device::Cpu)
            }
        }
    }
}

/// Maps an internal `candle_core::Error` into [`UdpipeError::Tensor`] with context.
pub(crate) fn map_candle_err(context: &str, err: candle_core::Error) -> UdpipeError {
    UdpipeError::Tensor(format!("{context}: {err}"))
}

/// Computes an overflow-free differentiable sigmoid `0.5 * (1 + tanh(0.5 * x))` using `candle-core` alone.
// DD:DQ-61 — Implement candle-core-only exact autograd sigmoid and max-subtracted log_softmax without candle-nn.
pub(crate) fn tensor_sigmoid(x: &Tensor) -> UdpipeResult<Tensor> {
    let half = x
        .affine(0.5, 0.0)
        .map_err(|err| map_candle_err("sigmoid affine(0.5)", err))?;
    let th = half
        .tanh()
        .map_err(|err| map_candle_err("sigmoid tanh", err))?;
    th.affine(0.5, 0.5)
        .map_err(|err| map_candle_err("sigmoid affine(0.5, 0.5)", err))
}

/// Computes numerically stable differentiable `log_softmax` along `dim` using `candle-core` alone.
pub(crate) fn tensor_log_softmax(x: &Tensor, dim: usize) -> UdpipeResult<Tensor> {
    let max = x
        .max_keepdim(dim)
        .map_err(|err| map_candle_err("log_softmax max_keepdim", err))?
        .detach();
    let shifted = x
        .broadcast_sub(&max)
        .map_err(|err| map_candle_err("log_softmax broadcast_sub(max)", err))?;
    let exp = shifted
        .exp()
        .map_err(|err| map_candle_err("log_softmax exp", err))?;
    let sum_exp = exp
        .sum_keepdim(dim)
        .map_err(|err| map_candle_err("log_softmax sum_keepdim", err))?;
    let lse = sum_exp
        .log()
        .map_err(|err| map_candle_err("log_softmax log", err))?;
    shifted
        .broadcast_sub(&lse)
        .map_err(|err| map_candle_err("log_softmax broadcast_sub(lse)", err))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_cpu_and_auto_and_rejects_uncompiled_gpu_devices() {
        assert_eq!(TrainDevice::default(), TrainDevice::Cpu);
        assert_eq!(TrainDevice::Cpu.resolved_description().unwrap(), "cpu");

        let auto_desc = TrainDevice::Auto.resolved_description().unwrap();
        if !TrainDevice::is_gpu_compiled() {
            assert_eq!(auto_desc, "cpu");
        }

        if !TrainDevice::is_cuda_compiled() {
            let err = TrainDevice::Cuda(0).resolved_description().unwrap_err();
            assert!(matches!(err, UdpipeError::Config(_)));
        }

        if !TrainDevice::is_metal_compiled() {
            let err = TrainDevice::Metal(0).resolved_description().unwrap_err();
            assert!(matches!(err, UdpipeError::Config(_)));
        }
    }

    #[test]
    fn sigmoid_and_log_softmax_are_numerically_stable_and_differentiable() {
        let dev = Device::Cpu;
        let v = candle_core::Var::from_slice(&[-1000.0_f32, 0.0, 2.0, 1000.0], (4,), &dev).unwrap();
        let sig = tensor_sigmoid(v.as_tensor()).unwrap();
        let vals = sig.to_vec1::<f32>().unwrap();
        assert!(vals.iter().all(|x| x.is_finite()));
        assert!((vals[0] - 0.0).abs() < 1e-6);
        assert!((vals[1] - 0.5).abs() < 1e-6);
        assert!((vals[2] - (1.0 / (1.0 + (-2.0_f32).exp()))).abs() < 1e-6);
        assert!((vals[3] - 1.0).abs() < 1e-6);

        let loss = sig.sum_all().unwrap();
        let grads = loss.backward().unwrap();
        let g = grads.get(v.as_tensor()).unwrap().to_vec1::<f32>().unwrap();
        // d/dx sigmoid(0) = 0.25
        assert!((g[1] - 0.25).abs() < 1e-5);

        let logits =
            candle_core::Var::from_slice(&[1000.0_f32, 1001.0, 999.0], (1, 3), &dev).unwrap();
        let lsm = tensor_log_softmax(logits.as_tensor(), 1).unwrap();
        let lsm_vals = lsm.to_vec2::<f32>().unwrap();
        let prob_sum: f32 = lsm_vals[0].iter().map(|x| x.exp()).sum();
        assert!((prob_sum - 1.0).abs() < 1e-5);
        let lsm_grads = lsm.sum_all().unwrap().backward().unwrap();
        assert!(lsm_grads.get(logits.as_tensor()).is_some());
    }
}
