"""
CUDA Error Handling Module

This module defines custom exceptions for CUDA operations.
"""

class CudaError(Exception):
    """Base exception for CUDA errors."""
    def __init__(self, message, error_code=None):
        self.message = message
        self.error_code = error_code
        super().__init__(self.message)


class CudaSuccess(CudaError):
    """Exception raised when CUDA operation succeeds."""
    pass


class CudaInvalidValue(CudaError):
    """Exception for invalid values passed to CUDA API."""
    pass


class CudaOutOfMemory(CudaError):
    """Exception for out-of-memory conditions in CUDA."""
    pass


class CudaNotSupported(CudaError):
    """Exception for unsupported CUDA features."""
    pass
