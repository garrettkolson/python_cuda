# CUDA Driver in Python

This project implements a Python-based CUDA driver interface that demonstrates
the core concepts of a CUDA driver that could be implemented in Rust.

## Features

- Device enumeration and management
- Context creation and activation
- Module loading
- Error handling

## Usage Example

```python
from cuda_driver import CudaDriver

# Initialize the driver
driver = CudaDriver()
driver.initialize()

# Get device count
print(f"Number of devices: {driver.get_device_count()}")

# Get devices
devices = driver.get_available_devices()
for device in devices:
    print(device)

# Create and activate context
context = driver.create_context(0)
driver.set_active_context(context)

# Load a module
module = driver.load_module("my_kernel")

# Cleanup
driver.cleanup()
```

## Architecture

The implementation follows a similar pattern to what you'd see in a Rust CUDA driver:

1. **CudaDriver**: Main entry point managing devices and contexts
2. **CudaDevice**: Represents a physical GPU device
3. **CudaContext**: Represents a logical CUDA execution context
4. **CudaModule**: Represents compiled CUDA kernel code
5. **CudaError**: Custom exception handling

## Implementation Notes

This is a simulation of a CUDA driver. A real implementation would:

- Use the actual CUDA Driver API (libcuda.so or nvcuda.dll)
- Handle low-level memory management
- Provide actual kernel launching functionality
- Support for CUDA streams and events

In a Rust implementation, you would typically use FFI to bind to the CUDA Driver API.
