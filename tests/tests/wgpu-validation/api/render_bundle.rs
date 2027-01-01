//! Tests of [`wgpu::RenderBundle`] and related.

use wgpu_test::{fail, valid};

/// A render bundle that binds a uniform buffer and a sampled texture through two
/// bind groups, in turn at each draw. Before them, it sets a group of another
/// buffer, which it replaces before any draw.
struct Bundle {
    device: wgpu::Device,
    queue: wgpu::Queue,
    buffer: wgpu::Buffer,
    replaced: wgpu::Buffer,
    texture: wgpu::Texture,
    target: wgpu::TextureView,
    bundle: wgpu::RenderBundle,
}

impl Bundle {
    const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

    fn new() -> Self {
        let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
        let uniform = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM,
                mapped_at_creation: false,
            })
        };
        let buffer = uniform("uniform");
        let replaced = uniform("replaced");
        let texture_descriptor = |label, usage| wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Self::FORMAT,
            usage,
            view_formats: &[],
        };
        let texture = device.create_texture(&texture_descriptor(
            "sampled",
            wgpu::TextureUsages::TEXTURE_BINDING,
        ));
        let target = device
            .create_texture(&texture_descriptor(
                "target",
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ))
            .create_view(&wgpu::TextureViewDescriptor::default());

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "
                @group(0) @binding(0) var<uniform> position: vec4<f32>;
                @group(0) @binding(1) var sampled: texture_2d<f32>;
                @vertex
                fn vs_main() -> @builtin(position) vec4<f32> {
                    return position;
                }
                @fragment
                fn fs_main() -> @location(0) vec4<f32> {
                    return textureLoad(sampled, vec2<i32>(0), 0);
                }
                "
                .into(),
            ),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                targets: &[Some(Self::FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = |buffer: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                ],
            })
        };
        let bind_groups = [bind_group(&buffer), bind_group(&buffer)];
        let replaced_group = bind_group(&replaced);

        let mut encoder =
            device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                label: None,
                color_formats: &[Some(Self::FORMAT)],
                depth_stencil: None,
                sample_count: 1,
                multiview: None,
            });
        encoder.set_pipeline(&pipeline);
        encoder.set_bind_group(0, &replaced_group, &[]);
        for bind_group in bind_groups.iter().cycle().take(4) {
            encoder.set_bind_group(0, bind_group, &[]);
            encoder.draw(0..1, 0..1);
        }
        let bundle = encoder.finish(&wgpu::RenderBundleDescriptor::default());

        Self {
            device,
            queue,
            buffer,
            replaced,
            texture,
            target,
            bundle,
        }
    }

    /// Executes the bundle twice in a render pass and submits it.
    fn execute(&self) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations::default(),
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            })
            .execute_bundles([&self.bundle, &self.bundle]);
        self.queue.submit([encoder.finish()]);
    }
}

/// Asserts that executing `bundle` fails at its `execute_bundle` command, which
/// then encodes none of the bundle's commands. A destroyed resource's error is
/// reported at submission either way: this checks that it comes from the bundle's
/// execution, not from the submission's own check of the command buffer.
fn assert_destroyed_at_execution(bundle: &Bundle, resource: &str) {
    let scope = bundle
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);
    bundle.execute();
    let error = pollster::block_on(scope.pop())
        .expect("expected a validation error")
        .to_string();
    let (_, cause) = error
        .split_once("In a execute_bundle command")
        .unwrap_or_else(|| panic!("not reported at execution:\n{error}"));
    assert!(
        cause.contains(&format!("{resource} has been destroyed")),
        "{error}"
    );
}

#[test]
fn render_bundle_with_live_resources_executes() {
    let bundle = Bundle::new();
    valid(&bundle.device, || bundle.execute());
}

/// A destroyed resource's bind groups keep their raw groups until a later device
/// poll, so executing a bundle must check the resources themselves.
#[test]
fn render_bundle_with_destroyed_buffer_fails() {
    let bundle = Bundle::new();
    bundle.buffer.destroy();
    assert_destroyed_at_execution(&bundle, "Buffer with 'uniform' label");
}

#[test]
fn render_bundle_with_destroyed_texture_fails() {
    let bundle = Bundle::new();
    bundle.texture.destroy();
    assert_destroyed_at_execution(&bundle, "Texture with 'sampled' label");
}

/// A replaced group is never bound, but its resources are the bundle's, which
/// executing it checks as a whole.
#[test]
fn render_bundle_with_destroyed_replaced_buffer_fails() {
    let bundle = Bundle::new();
    bundle.replaced.destroy();
    assert_destroyed_at_execution(&bundle, "Buffer with 'replaced' label");
}

/// A pipeline without vertex buffers, for render bundles of indirect draws.
struct IndirectDraws {
    device: wgpu::Device,
    /// Kept so that the device can encode commands.
    _queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
}

impl IndirectDraws {
    const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

    fn new(features: wgpu::Features) -> Self {
        let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor {
            required_features: features,
            ..Default::default()
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "
                @vertex
                fn vs_main() -> @builtin(position) vec4<f32> {
                    return vec4<f32>(0.0);
                }
                @fragment
                fn fs_main() -> @location(0) vec4<f32> {
                    return vec4<f32>(1.0);
                }
                "
                .into(),
            ),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                targets: &[Some(Self::FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            device,
            _queue: queue,
            pipeline,
        }
    }

    fn buffer(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        })
    }

    /// A bundle of the draws `record` records after setting the pipeline.
    fn bundle<'a>(
        &'a self,
        record: impl FnOnce(&mut wgpu::RenderBundleEncoder<'a>),
    ) -> wgpu::RenderBundle {
        let mut encoder =
            self.device
                .create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                    label: None,
                    color_formats: &[Some(Self::FORMAT)],
                    depth_stencil: None,
                    sample_count: 1,
                    multiview: None,
                });
        encoder.set_pipeline(&self.pipeline);
        record(&mut encoder);
        encoder.finish(&wgpu::RenderBundleDescriptor::default())
    }
}

/// Size of `wgpu::util::DrawIndexedIndirectArgs`, the larger of the two draws' arguments.
const INDEXED_ARGS: u64 = 20;

/// A bundle accepts every form of multi-draw. Executing them runs indirect validation,
/// which the noop backend's limits fail: the GPU tests in `draw_indirect.rs` execute them.
#[test]
fn render_bundle_multi_draws_finish() {
    let draws = IndirectDraws::new(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
    let indirect = draws.buffer("indirect", 3 * INDEXED_ARGS);
    let count = draws.buffer("count", 8);
    let index = draws.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("index"),
        size: 12,
        usage: wgpu::BufferUsages::INDEX,
        mapped_at_creation: false,
    });
    draws.bundle(|encoder| {
        encoder.multi_draw_indirect(&indirect, 0, 3);
        encoder.multi_draw_indirect(&indirect, 4, 0);
        encoder.multi_draw_indirect_count(&indirect, 12, &count, 4, 3);
        encoder.set_index_buffer(index.slice(..), wgpu::IndexFormat::Uint32);
        encoder.multi_draw_indexed_indirect(&indirect, 0, 3);
        encoder.multi_draw_indexed_indirect_count(&indirect, 0, &count, 0, 3);
    });
}

#[test]
#[should_panic = "Indirect draw arguments of 48 bytes (count = 3) starting at 4 would overrun buffer size of 48"]
fn render_bundle_multi_draw_beyond_buffer_fails() {
    let draws = IndirectDraws::new(wgpu::Features::empty());
    let indirect = draws.buffer("indirect", 48);
    draws.bundle(|encoder| encoder.multi_draw_indirect(&indirect, 4, 3));
}

#[test]
#[should_panic = "Indirect buffer offset 2 is not a multiple of 4"]
fn render_bundle_multi_draw_unaligned_offset_fails() {
    let draws = IndirectDraws::new(wgpu::Features::empty());
    let indirect = draws.buffer("indirect", 48);
    draws.bundle(|encoder| encoder.multi_draw_indirect(&indirect, 2, 2));
}

#[test]
#[should_panic = "are required but not enabled on the device"]
fn render_bundle_multi_draw_count_requires_feature() {
    let draws = IndirectDraws::new(wgpu::Features::empty());
    let indirect = draws.buffer("indirect", 48);
    let count = draws.buffer("count", 4);
    draws.bundle(|encoder| encoder.multi_draw_indirect_count(&indirect, 0, &count, 0, 3));
}

#[test]
#[should_panic = "Indirect draw arguments of 64 bytes (count = 4) starting at 0 would overrun buffer size of 48"]
fn render_bundle_multi_draw_count_beyond_buffer_fails() {
    let draws = IndirectDraws::new(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
    let indirect = draws.buffer("indirect", 48);
    let count = draws.buffer("count", 4);
    draws.bundle(|encoder| encoder.multi_draw_indirect_count(&indirect, 0, &count, 0, 4));
}

#[test]
#[should_panic = "Indirect draw count of 4 bytes starting at 8 would overrun buffer of size 8"]
fn render_bundle_multi_draw_count_beyond_count_buffer_fails() {
    let draws = IndirectDraws::new(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
    let indirect = draws.buffer("indirect", 48);
    let count = draws.buffer("count", 8);
    draws.bundle(|encoder| encoder.multi_draw_indirect_count(&indirect, 0, &count, 8, 3));
}

#[test]
#[should_panic = "Indirect count buffer offset 2 is not a multiple of 4"]
fn render_bundle_multi_draw_count_unaligned_count_offset_fails() {
    let draws = IndirectDraws::new(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
    let indirect = draws.buffer("indirect", 48);
    let count = draws.buffer("count", 8);
    draws.bundle(|encoder| encoder.multi_draw_indirect_count(&indirect, 0, &count, 2, 1));
}

/// A render pass checks the count offset like a bundle.
#[test]
fn render_pass_multi_draw_count_unaligned_count_offset_fails() {
    let draws = IndirectDraws::new(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
    let indirect = draws.buffer("indirect", 48);
    let count = draws.buffer("count", 8);
    let target = draws
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: IndirectDraws::FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = draws
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations::default(),
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&draws.pipeline);
        pass.multi_draw_indirect_count(&indirect, 0, &count, 2, 1);
    }
    fail(
        &draws.device,
        || encoder.finish(),
        Some("Indirect count buffer offset 2 is not a multiple of 4"),
    );
}
