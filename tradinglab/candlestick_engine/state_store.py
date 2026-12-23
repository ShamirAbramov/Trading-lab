"""Compatibility name for the single durable SQLite state store [DOT].

Do not create another parallel ledger: StateStore is the existing StateManager.
"""
from .state_manager import StateManager, StateError
StateStore = StateManager
__all__ = ['StateStore', 'StateManager', 'StateError']
