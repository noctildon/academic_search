"""Workflows module for academic search system."""

from .synthesis_workflow import create_synthesis_step, create_academic_workflow

__all__ = [
    "create_synthesis_step",
    "create_academic_workflow",
]
