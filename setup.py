"""
Setup script for AnyTool-Agent.
"""
from setuptools import setup, find_packages

setup(
    name="anytool-agent",
    version="1.0.0",
    description="RL training framework for tool-using LLM agents with EGPO",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    license="Apache License 2.0",
    packages=find_packages(include=[
        "anytool_agent",
        "anytool_agent.*",
        "env_service",
        "env_service.*",
    ]),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.40.0",
        "accelerate",
        "hydra-core",
        "omegaconf",
        "ray[default]",
        "fastapi",
        "uvicorn",
        "requests",
        "loguru",
        "wandb",
        "pydantic>=2.0",
        "python-dotenv",
        "numpy",
        "pandas",
        "tqdm",
    ],
)
