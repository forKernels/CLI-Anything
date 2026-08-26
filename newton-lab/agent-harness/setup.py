#!/usr/bin/env python3
"""
setup.py for cli-anything-newton-lab

Install with: pip install -e .
Or publish to PyPI: python -m build && twine upload dist/*

Note what is NOT declared here: newton, warp and mujoco. They are not
installable into this interpreter in any useful sense - the build that matters
is the one Blender's Python loads out of a deps directory, and this CLI drives
that interpreter as a subprocess. Declaring them as requirements would install
a SECOND engine that no bake ever runs.
"""

from setuptools import setup, find_namespace_packages

with open("cli_anything/newton_lab/README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="cli-anything-newton-lab",
    version="1.0.0",
    author="cli-anything contributors",
    author_email="",
    description=(
        "CLI harness for NVIDIA Newton - interrogate and exercise an "
        "installed newton build. Requires Blender's Python with newton+warp."
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/HKUDS/CLI-Anything",
    packages=find_namespace_packages(include=["cli_anything.*"]),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Physics",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
    ],
    python_requires=">=3.10",
    install_requires=[
        "click>=8.0.0",
        "prompt-toolkit>=3.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            # The cli-anything convention, and the short name the harness is
            # actually called by. Both point at the same entry point.
            "cli-anything-newton-lab=cli_anything.newton_lab.newton_cli:main",
            "newton-lab-cli=cli_anything.newton_lab.newton_cli:main",
        ],
    },
    package_data={
        "cli_anything.newton_lab": ["skills/*.md", "runner/*.py"],
    },
    include_package_data=True,
    zip_safe=False,
)
