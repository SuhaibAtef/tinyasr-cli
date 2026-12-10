//! Optional GPU execution for large linear layers. Copyright (C) 2026 TinyASR CLI contributors.
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::{Arc, Mutex, OnceLock, mpsc};

use wgpu::util::DeviceExt;
use wgpu::*;

static GPU: OnceLock<Gpu> = OnceLock::new();
const TILE: usize = 16;

/// Select an available hardware adapter, preferring a discrete GPU, and return its name.
pub fn enable(index: usize) -> Result<String, String> {
    let mut adapters: Vec<_> = adapters()
        .into_iter()
        .filter(|adapter| {
            matches!(adapter.get_info().device_type, DeviceType::DiscreteGpu | DeviceType::IntegratedGpu | DeviceType::VirtualGpu)
        })
        .collect();
    adapters.sort_by_key(|adapter| match adapter.get_info().device_type {
        DeviceType::DiscreteGpu => 0,
        DeviceType::IntegratedGpu => 1,
        _ => 2,
    });
    let adapter = adapters.get(index).ok_or_else(|| {
        format!("GPU {index} unavailable ({} hardware adapters); check the Vulkan or Metal driver", adapters.len())
    })?;
    let gpu = Gpu::new(adapter)?;
    let name = adapter.get_info().name;
    GPU.set(gpu).map_err(|_| "GPU was already initialized")?;
    Ok(name)
}

/// Report device and readback errors before publishing a transcript.
pub fn check() -> Result<(), String> {
    match GPU.get() {
        Some(gpu) => gpu.check(),
        None => Ok(()),
    }
}

fn adapters() -> Vec<Adapter> {
    let backends = if cfg!(target_os = "macos") { Backends::METAL } else { Backends::VULKAN };
    Instance::new(&InstanceDescriptor { backends, ..Default::default() }).enumerate_adapters(backends)
}

pub(super) fn get() -> Option<&'static Gpu> {
    GPU.get().filter(|gpu| gpu.check().is_ok())
}

pub(super) struct Gpu {
    device: Device,
    queue: Queue,
    pipeline: ComputePipeline,
    layout: BindGroupLayout,
    error: Arc<OnceLock<String>>,
    // Keep submission and readback paired if recognition runs on multiple workers.
    dispatch: Mutex<()>,
}

impl Gpu {
    fn new(adapter: &Adapter) -> Result<Self, String> {
        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor::default())).map_err(|err| err.to_string())?;
        let error = Arc::new(OnceLock::new());
        let on_error = error.clone();
        device.on_uncaptured_error(Arc::new(move |err: Error| {
            let _ = on_error.set(err.to_string());
        }));
        let on_lost = error.clone();
        device.set_device_lost_callback(move |_, reason| {
            let _ = on_lost.set(reason);
        });
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("TinyASR matrix multiplication"),
            source: ShaderSource::Wgsl(include_str!("matmul.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: None, compilation_options: Default::default(), cache: None,
        });
        if let Some(err) = error.get() {
            return Err(err.clone());
        }
        let layout = pipeline.get_bind_group_layout(0);
        Ok(Self { device, queue, pipeline, layout, error, dispatch: Mutex::new(()) })
    }

    fn check(&self) -> Result<(), String> {
        self.error.get().map_or(Ok(()), |err| Err(err.clone()))
    }

    pub(super) fn supports(&self, m: usize, n: usize, k: usize) -> bool {
        // shortcut: small layers stay on the CPU because dispatch transfers both activations and output.
        let limits = self.device.limits();
        let max_elements = limits.max_storage_buffer_binding_size as usize / size_of::<f32>();
        let groups = limits.max_compute_workgroups_per_dimension as usize;
        m >= 32 && m.saturating_mul(n).saturating_mul(k) >= 1 << 20
            && m.div_ceil(TILE) <= groups && n.div_ceil(TILE) <= groups
            && [m.saturating_mul(k), n.next_multiple_of(TILE).saturating_mul(k), m.saturating_mul(n)]
                .into_iter().all(|size| size != 0 && size <= max_elements)
    }

    pub(super) fn upload(&self, data: &[f32]) -> Buffer {
        self.init_buffer(data, BufferUsages::STORAGE)
    }

    fn init_buffer<T: bytemuck::NoUninit>(&self, data: &[T], usage: BufferUsages) -> Buffer {
        self.device.create_buffer_init(&util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(data), usage })
    }

    pub(super) fn multiply(&self, a: &[f32], m: usize, n: usize, k: usize, weights: &Buffer, bias: Option<&[f32]>) -> Option<Vec<f32>> {
        let _dispatch = self.dispatch.lock().expect("GPU dispatch lock poisoned");
        if self.error.get().is_some() {
            return None;
        }
        let input = self.upload(a);
        let zeros;
        let bias = match bias {
            Some(bias) => bias,
            None => {
                zeros = vec![0.0; n];
                &zeros
            }
        };
        let bias = self.upload(bias);
        let dims = self.init_buffer(&[m as u32, n as u32, k as u32, 0], BufferUsages::UNIFORM);
        let size = (m * n * size_of::<f32>()) as u64;
        let make_buffer = |usage| self.device.create_buffer(&BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let output = make_buffer(BufferUsages::STORAGE | BufferUsages::COPY_SRC);
        let staging = make_buffer(BufferUsages::COPY_DST | BufferUsages::MAP_READ);
        let entries = [&input, weights, &bias, &output, &dims].map(|buffer| buffer.as_entire_binding());
        let bind = self.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &core::array::from_fn::<_, 5, _>(|i| BindGroupEntry { binding: i as u32, resource: entries[i].clone() }),
        });
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(n.div_ceil(TILE) as u32, m.div_ceil(TILE) as u32, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
        if self.error.get().is_some() {
            return None;
        }
        let submission = self.queue.submit([encoder.finish()]);
        let (sender, receiver) = mpsc::channel();
        let slice = staging.slice(..);
        slice.map_async(MapMode::Read, move |result| { let _ = sender.send(result); });
        let result = self.device.poll(PollType::Wait { submission_index: Some(submission), timeout: None })
            .map_err(|err| err.to_string())
            .and_then(|_| receiver.try_recv().map_err(|err| err.to_string()))
            .and_then(|result| result.map_err(|err| err.to_string()));
        if let Err(err) = result {
            let _ = self.error.set(err);
            return None;
        }
        Some(bytemuck::cast_slice(&slice.get_mapped_range()).to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_multiply_matches_cpu() {
        if std::env::var_os("TINYASR_TEST_GPU").is_none() {
            return;
        }
        let adapter = adapters().into_iter().next().expect("test requires a Vulkan or Metal adapter");
        let gpu = Gpu::new(&adapter).unwrap();
        let (m, n, k) = (67_usize, 59_usize, 281_usize);
        let value = |i| (i % 23) as f32 / 23.0 - 0.5;
        let a: Vec<_> = (0..m * k).map(value).collect();
        let mut weights = vec![0.0; n.div_ceil(TILE) * k * TILE];
        for j in 0..n {
            for p in 0..k {
                weights[(j / TILE * k + p) * TILE + j % TILE] = value(j * k + p + 13);
            }
        }
        let bias: Vec<_> = (0..n).map(value).collect();
        assert!(gpu.supports(m, n, k));
        let out = gpu.multiply(&a, m, n, k, &gpu.upload(&weights), Some(&bias)).unwrap();
        gpu.check().unwrap();
        for i in 0..m {
            for j in 0..n {
                let expected = (0..k).fold(bias[j], |sum, p| sum + a[i * k + p] * value(j * k + p + 13));
                assert!((out[i * n + j] - expected).abs() < 0.0001, "cell ({i}, {j})");
            }
        }
    }
}
