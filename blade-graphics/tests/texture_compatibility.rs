//! End-to-end checks for one compatible texture/view/sampler/render combination.
//!
//! The GPU test compares two independent read paths for the same fixed
//! `Rgba8Unorm` texture: a direct texture-to-buffer copy and a nearest sampler
//! pass through an off-screen color target followed by another readback.

use blade_graphics as gpu;

const SIZE: gpu::Extent = gpu::Extent {
    width: 4,
    height: 4,
    depth: 1,
};
const ROW_BYTES: u32 = SIZE.width * 4;
const PIXEL_BYTES: usize = (SIZE.width * SIZE.height * 4) as usize;

#[derive(Clone, Copy)]
struct SampledTextureData {
    texture: gpu::TextureView,
    sampler: gpu::Sampler,
}

impl gpu::ShaderData for SampledTextureData {
    fn layout() -> gpu::ShaderDataLayout {
        gpu::ShaderDataLayout {
            bindings: vec![
                ("source_texture", gpu::ShaderBinding::Texture),
                ("source_sampler", gpu::ShaderBinding::Sampler),
            ],
        }
    }

    fn fill(&self, mut ctx: gpu::PipelineContext) {
        use gpu::ShaderBindable as _;
        self.texture.bind_to(&mut ctx, 0);
        self.sampler.bind_to(&mut ctx, 1);
    }
}

const SAMPLE_SHADER: &str = r#"
var source_texture: texture_2d<f32>;
var source_sampler: sampler;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vertex_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let uv = vec2<f32>(
        f32(vertex_index & 1u),
        f32((vertex_index & 2u) >> 1u),
    );
    var output: VertexOutput;
    output.uv = uv;
    output.position = vec4<f32>(2.0 * vec2<f32>(uv.x, 1.0 - uv.y) - 1.0, 0.0, 1.0);
    return output;
}

@fragment
fn fragment_main(input: VertexOutput) -> @location(0) vec4<f32> {
    return textureSampleLevel(source_texture, source_sampler, input.uv, 0.0);
}
"#;

fn pattern_pixels() -> Vec<u8> {
    let mut pixels = Vec::with_capacity(PIXEL_BYTES);
    for y in 0..SIZE.height {
        for x in 0..SIZE.width {
            pixels.extend_from_slice(&[
                (x * 60 + 10) as u8,
                (y * 60 + 20) as u8,
                (x * 15 + y * 15) as u8,
                255,
            ]);
        }
    }
    pixels
}

fn read_buffer(buffer: gpu::Buffer, length: usize) -> Vec<u8> {
    let mut pixels = vec![0u8; length];
    unsafe {
        std::ptr::copy_nonoverlapping(buffer.data(), pixels.as_mut_ptr(), length);
    }
    pixels
}

#[cfg(all(target_os = "linux", not(gles)))]
fn panic_message(f: impl FnOnce()) -> String {
    let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        .expect_err("an illegal texture combination must be rejected");
    payload
        .downcast_ref::<&'static str>()
        .map(|message| message.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "<unknown panic payload>".to_owned())
}

#[cfg(all(target_os = "linux", not(gles)))]
fn assert_panic_contains(f: impl FnOnce(), expected: &str) {
    let message = panic_message(f);
    assert!(
        message.contains(expected),
        "panic message {message:?} does not contain expected text {expected:?}"
    );
}

#[test]
fn compatibility_checks_reject_illegal_combinations_without_gpu() {
    let subresources = gpu::TextureSubresources::default();
    let color_view = gpu::TextureViewDesc {
        name: "illegal-color-view",
        format: gpu::TextureFormat::Rgba8Unorm,
        dimension: gpu::ViewDimension::D2,
        subresources: &subresources,
    };
    let comparison_sampler = gpu::SamplerDesc {
        compare: Some(gpu::CompareFunction::Less),
        ..Default::default()
    };

    assert!(
        gpu::compatibility::check_view_format(
            gpu::TextureFormat::Rgba8Unorm,
            gpu::TextureFormat::R32Float,
        )
        .is_err()
    );
    assert!(
        gpu::compatibility::check_sampler_for_view(
            gpu::TextureFormat::Rgba8Unorm,
            &comparison_sampler,
        )
        .is_err()
    );
    assert!(
        gpu::compatibility::check_texture_combination(
            gpu::TextureFormat::Rgba8Unorm,
            gpu::TextureUsage::RESOURCE,
            &color_view,
            Some(&comparison_sampler),
        )
        .is_err()
    );

    let depth_view = gpu::TextureViewDesc {
        name: "valid-depth-view",
        format: gpu::TextureFormat::Depth32Float,
        dimension: gpu::ViewDimension::D2,
        subresources: &subresources,
    };
    assert!(
        gpu::compatibility::check_texture_combination(
            gpu::TextureFormat::Depth32Float,
            gpu::TextureUsage::TARGET | gpu::TextureUsage::RESOURCE,
            &depth_view,
            Some(&comparison_sampler),
        )
        .is_ok()
    );
}

#[cfg(all(target_os = "linux", not(gles)))]
#[test]
#[ignore = "requires a working Vulkan context"]
fn gpu_creation_apis_reject_illegal_combinations() {
    let context = match unsafe { gpu::Context::init(gpu::ContextDesc::default()) } {
        Ok(context) => context,
        Err(error) => {
            println!("Skipping illegal-combination GPU test: {error:?}");
            return;
        }
    };

    let source = context.create_texture(gpu::TextureDesc {
        name: "illegal-view-source",
        format: gpu::TextureFormat::Rgba8Unorm,
        size: SIZE,
        array_layer_count: 1,
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        usage: gpu::TextureUsage::COPY | gpu::TextureUsage::RESOURCE,
        external: None,
    });
    assert_panic_contains(
        || {
            let _view = context.create_texture_view(
                source,
                gpu::TextureViewDesc {
                    name: "illegal-view",
                    format: gpu::TextureFormat::R32Float,
                    dimension: gpu::ViewDimension::D2,
                    subresources: &gpu::TextureSubresources::default(),
                },
            );
        },
        "not compatible with backing texture format",
    );
    context.destroy_texture(source);

    let shader = context.create_shader(gpu::ShaderDesc {
        source: SAMPLE_SHADER,
        naga_module: None,
    });
    let layout = <SampledTextureData as gpu::ShaderData>::layout();
    assert_panic_contains(
        || {
            let _pipeline = context.create_render_pipeline(gpu::RenderPipelineDesc {
                name: "illegal-color-target-format",
                data_layouts: &[&layout],
                vertex: shader.at("vertex_main"),
                vertex_fetches: &[],
                primitive: gpu::PrimitiveState {
                    topology: gpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: None,
                fragment: Some(shader.at("fragment_main")),
                color_targets: &[gpu::TextureFormat::Depth32Float.into()],
                multisample_state: gpu::MultisampleState::default(),
            });
        },
        "color render target format",
    );

    assert_panic_contains(
        || {
            let _texture = context.create_texture(gpu::TextureDesc {
                name: "unsupported-compressed-color-target",
                format: gpu::TextureFormat::Bc1Unorm,
                size: SIZE,
                array_layer_count: 1,
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                usage: gpu::TextureUsage::TARGET,
                external: None,
            });
        },
        "does not support requested usage",
    );

    assert_panic_contains(
        || {
            let _texture = context.create_texture(gpu::TextureDesc {
                name: "illegal-depth-storage",
                format: gpu::TextureFormat::Depth32Float,
                size: SIZE,
                array_layer_count: 1,
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                usage: gpu::TextureUsage::STORAGE,
                external: None,
            });
        },
        "does not support usage",
    );
}

#[test]
#[ignore = "requires a working Vulkan/GLES context"]
fn compatible_rgba8_two_read_paths_match() {
    let context = match unsafe { gpu::Context::init(gpu::ContextDesc::default()) } {
        Ok(context) => context,
        Err(error) => {
            println!("Skipping texture compatibility GPU test: {error:?}");
            return;
        }
    };
    println!(
        "GPU: {} ({:?})",
        context.device_information().device_name,
        context.device_information().driver_name
    );

    let format = gpu::TextureFormat::Rgba8Unorm;
    let pixels = pattern_pixels();

    let source = context.create_texture(gpu::TextureDesc {
        name: "compat-source",
        format,
        size: SIZE,
        array_layer_count: 1,
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        usage: gpu::TextureUsage::COPY | gpu::TextureUsage::RESOURCE,
        external: None,
    });
    let source_view = context.create_texture_view(
        source,
        gpu::TextureViewDesc {
            name: "compat-source-view",
            format,
            dimension: gpu::ViewDimension::D2,
            subresources: &gpu::TextureSubresources::default(),
        },
    );

    let output = context.create_texture(gpu::TextureDesc {
        name: "compat-sampled-output",
        format,
        size: SIZE,
        array_layer_count: 1,
        mip_level_count: 1,
        sample_count: 1,
        dimension: gpu::TextureDimension::D2,
        usage: gpu::TextureUsage::TARGET | gpu::TextureUsage::COPY,
        external: None,
    });
    let output_view = context.create_texture_view(
        output,
        gpu::TextureViewDesc {
            name: "compat-sampled-output-view",
            format,
            dimension: gpu::ViewDimension::D2,
            subresources: &gpu::TextureSubresources::default(),
        },
    );

    let upload = context.create_buffer(gpu::BufferDesc {
        name: "compat-upload",
        size: PIXEL_BYTES as u64,
        memory: gpu::Memory::Upload,
    });
    unsafe {
        std::ptr::copy_nonoverlapping(pixels.as_ptr(), upload.data(), PIXEL_BYTES);
    }

    let direct_readback = context.create_buffer(gpu::BufferDesc {
        name: "compat-direct-readback",
        size: PIXEL_BYTES as u64,
        memory: gpu::Memory::Shared,
    });
    let sampled_readback = context.create_buffer(gpu::BufferDesc {
        name: "compat-sampled-readback",
        size: PIXEL_BYTES as u64,
        memory: gpu::Memory::Shared,
    });

    let sampler = context.create_sampler(gpu::SamplerDesc {
        name: "compat-nearest",
        mag_filter: gpu::FilterMode::Nearest,
        min_filter: gpu::FilterMode::Nearest,
        mipmap_filter: gpu::FilterMode::Nearest,
        ..Default::default()
    });

    let shader = context.create_shader(gpu::ShaderDesc {
        source: SAMPLE_SHADER,
        naga_module: None,
    });
    let layout = <SampledTextureData as gpu::ShaderData>::layout();
    let mut pipeline = context.create_render_pipeline(gpu::RenderPipelineDesc {
        name: "compat-sample-pipeline",
        data_layouts: &[&layout],
        vertex: shader.at("vertex_main"),
        vertex_fetches: &[],
        primitive: gpu::PrimitiveState {
            topology: gpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        },
        depth_stencil: None,
        fragment: Some(shader.at("fragment_main")),
        color_targets: &[format.into()],
        multisample_state: gpu::MultisampleState::default(),
    });

    let mut encoder = context.create_command_encoder(gpu::CommandEncoderDesc {
        name: "compat-two-read-paths",
        buffer_count: 1,
        manual_barriers: false,
    });
    encoder.start();
    encoder.init_texture(source);
    encoder.init_texture(output);

    {
        let mut transfer = encoder.transfer("compat-upload");
        transfer.copy_buffer_to_texture(upload.at(0), ROW_BYTES, source.into(), SIZE);
    }
    {
        let mut transfer = encoder.transfer("compat-direct-read");
        transfer.copy_texture_to_buffer(source.into(), direct_readback.into(), ROW_BYTES, SIZE);
    }

    {
        let mut pass = encoder.render(
            "compat-sample-pass",
            gpu::RenderTargetSet {
                colors: &[gpu::RenderTarget {
                    view: output_view,
                    init_op: gpu::InitOp::Clear(gpu::TextureColor::OpaqueBlack),
                    finish_op: gpu::FinishOp::Store,
                }],
                depth_stencil: None,
            },
        );
        let mut render = pass.with(&pipeline);
        render.bind(
            0,
            &SampledTextureData {
                texture: source_view,
                sampler,
            },
        );
        render.draw(0, 4, 0, 1);
    }

    {
        let mut transfer = encoder.transfer("compat-sampled-read");
        transfer.copy_texture_to_buffer(output.into(), sampled_readback.into(), ROW_BYTES, SIZE);
    }

    let sync = context.submit(&mut encoder);
    assert!(
        context.wait_for(&sync, 30_000).unwrap(),
        "GPU readback timed out"
    );

    let direct = read_buffer(direct_readback, PIXEL_BYTES);
    let sampled = read_buffer(sampled_readback, PIXEL_BYTES);
    assert_eq!(
        direct, pixels,
        "direct texture readback did not preserve upload"
    );
    assert_eq!(
        sampled, direct,
        "sampled render path differs from direct texture readback:\ndirect={direct:?}\nsampled={sampled:?}"
    );
    assert!(
        sampled.iter().any(|&byte| byte != 0),
        "sampled path is all black"
    );

    context.destroy_sampler(sampler);
    context.destroy_render_pipeline(&mut pipeline);
    context.destroy_buffer(sampled_readback);
    context.destroy_buffer(direct_readback);
    context.destroy_buffer(upload);
    context.destroy_texture_view(output_view);
    context.destroy_texture(output);
    context.destroy_texture_view(source_view);
    context.destroy_texture(source);
    context.destroy_command_encoder(&mut encoder);
}
