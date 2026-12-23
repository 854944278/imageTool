"""
History management for Undo / Redo / Reset functionality in the image processing tool.
"""

from typing import Optional, List, Tuple
import numpy as np


class HistoryManager:
    """Manages the history of image edits with undo/redo stacks."""

    def __init__(self, max_history: int = 20):
        self.max_history = max_history
        self._original_image: Optional[np.ndarray] = None
        self._undo_stack: List[Tuple[np.ndarray, str]] = []
        self._redo_stack: List[Tuple[np.ndarray, str]] = []
        self._current_image: Optional[np.ndarray] = None
        self._current_description: str = "Initial"

    def set_initial_image(self, img: np.ndarray) -> None:
        """Initialize or reset with a newly opened image."""
        if img is None:
            self.clear()
            return
        self._original_image = img.copy()
        self._current_image = img.copy()
        self._current_description = "Original"
        self._undo_stack.clear()
        self._redo_stack.clear()

    def push_state(self, img: np.ndarray, description: str = "") -> None:
        """Commit a new image state to the undo history."""
        if img is None:
            return
        if self._current_image is not None:
            self._undo_stack.append((self._current_image.copy(), self._current_description))
            if len(self._undo_stack) > self.max_history:
                self._undo_stack.pop(0)

        self._current_image = img.copy()
        self._current_description = description
        # Any new edit invalidates redo stack
        self._redo_stack.clear()

    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def undo(self) -> Optional[np.ndarray]:
        """Undo last operation and return the previous image."""
        if not self.can_undo():
            return None
        
        # Save current state to redo
        if self._current_image is not None:
            self._redo_stack.append((self._current_image.copy(), self._current_description))
        
        prev_img, desc = self._undo_stack.pop()
        self._current_image = prev_img
        self._current_description = desc
        return self._current_image.copy()

    def redo(self) -> Optional[np.ndarray]:
        """Redo last undone operation and return the restored image."""
        if not self.can_redo():
            return None
        
        if self._current_image is not None:
            self._undo_stack.append((self._current_image.copy(), self._current_description))
        
        next_img, desc = self._redo_stack.pop()
        self._current_image = next_img
        self._current_description = desc
        return self._current_image.copy()

    def reset_to_original(self) -> Optional[np.ndarray]:
        """Reset image back to original state."""
        if self._original_image is None:
            return None
        self.push_state(self._original_image.copy(), "Reset to Original")
        return self._current_image.copy()

    @property
    def current_image(self) -> Optional[np.ndarray]:
        if self._current_image is None:
            return None
        return self._current_image.copy()

    @property
    def original_image(self) -> Optional[np.ndarray]:
        if self._original_image is None:
            return None
        return self._original_image.copy()

    @property
    def current_description(self) -> str:
        return self._current_description

    def clear(self) -> None:
        self._original_image = None
        self._current_image = None
        self._current_description = ""
        self._undo_stack.clear()
        self._redo_stack.clear()
