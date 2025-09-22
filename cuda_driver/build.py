#!/usr/bin/env python3
"""
Build script for CUDA Driver package.

This script helps with building and installing the CUDA driver package.
"""

import subprocess
import sys
import os


def run_command(command, cwd=None):
    """Run a command and return the result."""
    print(f"Running: {' '.join(command)}")
    try:
        result = subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True)
        print("Success!")
        return result
    except subprocess.CalledProcessError as e:
        print(f"Command failed with exit code {e.returncode}")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        raise


def build_package():
    """Build the CUDA driver package."""
    print("Building CUDA Driver package...")
    
    # Run setup.py build
    run_command([sys.executable, "setup.py", "build"])
    
    # Build wheel
    run_command([sys.executable, "setup.py", "bdist_wheel"])
    
    print("Package built successfully!")


def install_package():
    """Install the CUDA driver package."""
    print("Installing CUDA Driver package...")
    
    # Install in development mode
    run_command([sys.executable, "setup.py", "develop"])
    
    print("Package installed successfully!")


def main():
    """Main function."""
    if len(sys.argv) < 2:
        print("Usage: python build.py [build|install]")
        return
        
    action = sys.argv[1]
    
    if action == "build":
        build_package()
    elif action == "install":
        install_package()
    else:
        print(f"Unknown action: {action}")
        print("Valid actions: build, install")


if __name__ == "__main__":
    main()
