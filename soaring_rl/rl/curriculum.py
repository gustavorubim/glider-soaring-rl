"""
Curriculum learning manager for soaring training.

Progressively increases task difficulty based on agent performance.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
from collections import deque

import numpy as np


@dataclass
class CurriculumLevel:
    """Configuration for a curriculum difficulty level."""
    name: str
    task_distance_km: float
    thermal_density: float
    wind_speed: float
    max_time: float = 7200.0  # Maximum episode time (seconds)
    success_threshold: float = 0.7  # Required success rate to advance
    min_episodes: int = 100  # Minimum episodes before advancing


@dataclass
class CurriculumManager:
    """
    Manages curriculum learning progression.

    Tracks agent performance and automatically advances
    difficulty when success criteria are met.

    Usage:
        curriculum = CurriculumManager()
        env_config = curriculum.get_env_config()
        # ... run episodes ...
        curriculum.record_episode(success=True)
        if curriculum.should_advance():
            curriculum.advance_level()
    """

    levels: List[CurriculumLevel] = field(default_factory=list)
    current_level_idx: int = 0
    episode_history: deque = field(default_factory=lambda: deque(maxlen=100))
    total_episodes: int = 0
    level_episodes: int = 0

    def __post_init__(self):
        if not self.levels:
            self.levels = self._default_levels()

    def _default_levels(self) -> List[CurriculumLevel]:
        """Create default curriculum levels."""
        return [
            CurriculumLevel(
                name="easy",
                task_distance_km=20.0,
                thermal_density=0.6,
                wind_speed=1.0,
                max_time=1800.0,  # 30 minutes
                success_threshold=0.5,
                min_episodes=50,
            ),
            CurriculumLevel(
                name="medium",
                task_distance_km=40.0,
                thermal_density=0.4,
                wind_speed=3.0,
                max_time=3600.0,  # 1 hour
                success_threshold=0.5,
                min_episodes=100,
            ),
            CurriculumLevel(
                name="hard",
                task_distance_km=80.0,
                thermal_density=0.25,
                wind_speed=7.0,
                max_time=5400.0,  # 1.5 hours
                success_threshold=0.4,
                min_episodes=150,
            ),
            CurriculumLevel(
                name="expert",
                task_distance_km=120.0,
                thermal_density=0.2,
                wind_speed=12.0,
                max_time=7200.0,  # 2 hours
                success_threshold=0.3,
                min_episodes=200,
            ),
        ]

    @property
    def current_level(self) -> CurriculumLevel:
        """Get current difficulty level."""
        return self.levels[self.current_level_idx]

    @property
    def is_max_level(self) -> bool:
        """Check if at maximum difficulty."""
        return self.current_level_idx >= len(self.levels) - 1

    def get_env_config(self) -> Dict[str, float]:
        """Get environment configuration for current level."""
        level = self.current_level
        return {
            'task_distance_km': level.task_distance_km,
            'thermal_density': level.thermal_density,
            'wind_speed': level.wind_speed,
            'max_time': level.max_time,
        }

    def record_episode(
        self,
        success: bool,
        reward: Optional[float] = None,
        info: Optional[Dict] = None,
    ):
        """
        Record episode result.

        Args:
            success: Whether episode was successful (task completed)
            reward: Episode reward (optional)
            info: Additional episode info (optional)
        """
        self.episode_history.append({
            'success': success,
            'reward': reward,
            'info': info,
            'level': self.current_level_idx,
        })
        self.total_episodes += 1
        self.level_episodes += 1

    def get_success_rate(self, window: Optional[int] = None) -> float:
        """
        Calculate recent success rate.

        Args:
            window: Number of recent episodes to consider (default: all in history)

        Returns:
            Success rate as fraction
        """
        if not self.episode_history:
            return 0.0

        if window is None:
            episodes = list(self.episode_history)
        else:
            episodes = list(self.episode_history)[-window:]

        # Only count episodes from current level
        current_level_episodes = [
            e for e in episodes
            if e['level'] == self.current_level_idx
        ]

        if not current_level_episodes:
            return 0.0

        successes = sum(1 for e in current_level_episodes if e['success'])
        return successes / len(current_level_episodes)

    def should_advance(self) -> bool:
        """
        Check if agent should advance to next level.

        Returns:
            True if criteria met for advancement
        """
        if self.is_max_level:
            return False

        level = self.current_level

        # Need minimum episodes at this level
        if self.level_episodes < level.min_episodes:
            return False

        # Check success rate
        success_rate = self.get_success_rate()
        return success_rate >= level.success_threshold

    def advance_level(self) -> bool:
        """
        Advance to next difficulty level.

        Returns:
            True if advanced, False if already at max
        """
        if self.is_max_level:
            return False

        self.current_level_idx += 1
        self.level_episodes = 0
        print(f"\n{'='*50}")
        print(f"CURRICULUM: Advanced to level '{self.current_level.name}'")
        print(f"  Task distance: {self.current_level.task_distance_km} km")
        print(f"  Thermal density: {self.current_level.thermal_density}")
        print(f"  Wind speed: {self.current_level.wind_speed} m/s")
        print(f"{'='*50}\n")
        return True

    def get_stats(self) -> Dict:
        """Get curriculum statistics."""
        return {
            'current_level': self.current_level.name,
            'level_idx': self.current_level_idx,
            'total_episodes': self.total_episodes,
            'level_episodes': self.level_episodes,
            'success_rate': self.get_success_rate(),
            'is_max_level': self.is_max_level,
        }

    def reset(self):
        """Reset curriculum to initial state."""
        self.current_level_idx = 0
        self.episode_history.clear()
        self.total_episodes = 0
        self.level_episodes = 0


class CurriculumCallback:
    """
    Callback for integrating curriculum with SB3 training.

    Automatically advances curriculum based on episode outcomes.
    """

    def __init__(
        self,
        curriculum: CurriculumManager,
        env_update_fn: Callable[[Dict], None],
        check_freq: int = 10,
    ):
        """
        Initialize callback.

        Args:
            curriculum: Curriculum manager
            env_update_fn: Function to update environment config
            check_freq: How often to check for advancement (episodes)
        """
        self.curriculum = curriculum
        self.env_update_fn = env_update_fn
        self.check_freq = check_freq
        self._episode_count = 0

    def on_episode_end(
        self,
        success: bool,
        reward: float,
        info: Dict,
    ):
        """
        Called at end of each episode.

        Args:
            success: Whether task was completed
            reward: Episode reward
            info: Episode info dict
        """
        self.curriculum.record_episode(success, reward, info)
        self._episode_count += 1

        if self._episode_count % self.check_freq == 0:
            if self.curriculum.should_advance():
                self.curriculum.advance_level()
                self.env_update_fn(self.curriculum.get_env_config())

    def get_stats(self) -> Dict:
        """Get curriculum statistics."""
        return self.curriculum.get_stats()
