from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="cuda-driver",
    version="0.1.0",
    author="CUDA Driver Team",
    author_email="dev@example.com",
    description="A Python implementation of CUDA driver functionality",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/example/cuda-driver",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.6',
    install_requires=[],
)