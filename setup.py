from setuptools import setup, find_packages

setup(
    name="afv",
    version="1.0.0",
    description="Agentic Feedback Vortex — official implementation",
    author="Aditya Diwan",
    author_email="diwanaditya964@gmail.com",
    url="https://github.com/diwanaditya/afv",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0.0", "jupyter>=1.0.0"],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.9",
    ],
)
