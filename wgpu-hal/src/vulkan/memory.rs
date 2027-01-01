use ash::vk;
use naga::FastHashMap;

/// gpu-allocator's allocator, with a count of the `VkDeviceMemory` objects that it and
/// wgpu-hal's imports hold. Vulkan allows at most `maxMemoryAllocationCount` of them
/// (VUID-vkAllocateMemory-maxMemoryAllocationCount-04101), which gpu-allocator doesn't check:
/// any allocation may create a shared block, a block of its own for a resource larger than the
/// current block size, or dedicated memory.
pub(super) struct MemoryAllocator {
    pub(super) raw: gpu_allocator::vulkan::Allocator,
    /// The live allocations of each memory object. The empty block that `raw` keeps for the
    /// next allocations of a memory type counts 0.
    memory_objects: FastHashMap<vk::DeviceMemory, usize>,
    /// `VkPhysicalDeviceLimits::maxMemoryAllocationCount`.
    max_memory_objects: usize,
}

impl MemoryAllocator {
    pub(super) fn new(raw: gpu_allocator::vulkan::Allocator, max_memory_objects: u32) -> Self {
        Self {
            raw,
            memory_objects: FastHashMap::default(),
            max_memory_objects: max_memory_objects as usize,
        }
    }

    /// The memory objects that are live.
    pub(super) fn memory_objects(&self) -> usize {
        self.memory_objects.len()
    }

    /// Whether an image may have dedicated memory. As in VMA, dedicated memory stops at 3/4 of
    /// `maxMemoryAllocationCount` and leaves the rest to shared blocks.
    pub(super) fn may_dedicate(&self) -> bool {
        self.memory_objects.len() < self.max_memory_objects / 4 * 3
    }

    /// Fails with `OutOfMemory` once `maxMemoryAllocationCount` memory objects are live, before
    /// a call that could allocate one more.
    pub(super) fn check_room(&self) -> Result<(), crate::DeviceError> {
        if self.memory_objects.len() < self.max_memory_objects {
            Ok(())
        } else {
            log::warn!(
                "{} memory objects are live, the device's maxMemoryAllocationCount",
                self.max_memory_objects
            );
            Err(crate::DeviceError::OutOfMemory)
        }
    }

    /// Allocates `desc`. At the limit it fails even when a block could hold `desc`:
    /// gpu-allocator can't be asked not to allocate a new one.
    pub(super) fn allocate(
        &mut self,
        desc: &gpu_allocator::vulkan::AllocationCreateDesc<'_>,
    ) -> Result<gpu_allocator::vulkan::Allocation, crate::DeviceError> {
        self.check_room()?;
        let allocation = self.raw.allocate(desc)?;
        *self
            .memory_objects
            .entry(unsafe { allocation.memory() })
            .or_default() += 1;
        Ok(allocation)
    }

    pub(super) fn free(
        &mut self,
        allocation: gpu_allocator::vulkan::Allocation,
    ) -> Result<(), gpu_allocator::AllocationError> {
        let memory = unsafe { allocation.memory() };
        let Some(&count) = self.memory_objects.get(&memory) else {
            return self.raw.free(allocation);
        };
        // Freeing the last allocation of a block destroys the block, unless it's the block
        // that gpu-allocator keeps for its memory type; only the capacity tells which.
        let capacity = (count == 1).then(|| self.raw.capacity());
        self.raw.free(allocation)?;
        match capacity {
            None => {
                self.memory_objects.insert(memory, count - 1);
            }
            Some(capacity) if self.raw.capacity() < capacity => {
                self.memory_objects.remove(&memory);
            }
            Some(_) => {
                self.memory_objects.insert(memory, 0);
            }
        }
        Ok(())
    }

    /// Counts `memory`, allocated outside `raw`, until [`Self::remove_memory`].
    pub(super) fn add_memory(&mut self, memory: vk::DeviceMemory) {
        self.memory_objects.insert(memory, 1);
    }

    /// Stops counting `memory`, if it was counted.
    pub(super) fn remove_memory(&mut self, memory: vk::DeviceMemory) {
        self.memory_objects.remove(&memory);
    }
}
