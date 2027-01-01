use wgpu::{
    AllocatorReport, Backends, Extent3d, TextureDescriptor, TextureDimension, TextureFormat,
    TextureUsages,
};
use wgpu_test::{gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.push(LARGE_TEXTURES_GET_THEIR_OWN_MEMORY);
}

/// The size of the allocation `name`, the size of the memory block that holds it, and the
/// number of allocations in that block.
fn block_of(report: &AllocatorReport, name: &str) -> (u64, u64, usize) {
    let index = report
        .allocations
        .iter()
        .position(|allocation| allocation.name == name)
        .unwrap_or_else(|| panic!("no allocation {name:?}"));
    let block = report
        .blocks
        .iter()
        .find(|block| block.allocations.contains(&index))
        .unwrap();
    (
        report.allocations[index].size,
        block.size,
        block.allocations.len(),
    )
}

/// Vulkan gives a texture of at least 2 MiB a memory block of exactly its size, so that its
/// memory is never a fraction of a shared block; smaller textures share blocks.
#[gpu_test]
static LARGE_TEXTURES_GET_THEIR_OWN_MEMORY: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().skip(FailureCase::backend(!Backends::VULKAN)))
    .run_sync(|ctx| {
        let texture = |label, size, mip_level_count| {
            ctx.device.create_texture(&TextureDescriptor {
                label: Some(label),
                size: Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
                mip_level_count,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        // 4 MiB, 5.3 MiB with mips, and two of 256 KiB.
        let _textures = [
            texture("large", 1024, 1),
            texture("large with mips", 1024, 11),
            texture("small", 256, 1),
            texture("other small", 256, 1),
        ];

        let report = ctx.device.generate_allocator_report().unwrap();
        for name in ["large", "large with mips"] {
            let (size, block_size, allocations) = block_of(&report, name);
            assert_eq!((block_size, allocations), (size, 1), "{name}");
        }
        for name in ["small", "other small"] {
            let (size, block_size, _) = block_of(&report, name);
            assert!(block_size > size, "{name} has a block of its own");
        }
    });
