"""
Test script for CUDA Driver implementation.

This script demonstrates how the CUDA driver would be used in practice.
"""

from cuda_driver import CudaDriver, CudaError


def test_cuda_driver():
    """Test the CUDA driver functionality."""
    print("=== CUDA Driver Test ===\n")
    
    # Create driver instance
    driver = CudaDriver()
    
    try:
        # Initialize the driver
        print("Initializing CUDA driver...")
        driver.initialize()
        
        # Get device count
        device_count = driver.get_device_count()
        print(f"Number of CUDA devices: {device_count}")
        
        # List all devices
        print("\nAvailable devices:")
        devices = driver.get_available_devices()
        for i, device in enumerate(devices):
            print(f"  {i}: {device}")
            
        # Create context for first device
        print("\nCreating context for device 0...")
        context = driver.create_context(0)
        
        # Activate context
        print("Activating context...")
        driver.set_active_context(context)
        
        # Load a module
        print("\nLoading CUDA module...")
        module = driver.load_module("vector_add_kernel")
        
        print("\n=== Test completed successfully ===")
        
    except CudaError as e:
        print(f"CUDA Error: {e.message}")
        if e.error_code:
            print(f"Error code: {e.error_code}")
        
    except Exception as e:
        print(f"Unexpected error: {e}")
        
    finally:
        # Cleanup
        print("\nCleaning up...")
        driver.cleanup()
        

def main():
    """Main test function."""
    test_cuda_driver()


if __name__ == "__main__":
    main()
