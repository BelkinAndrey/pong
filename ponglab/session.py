from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


ENV_ID = "ALE/Breakout-v5"
GAME_TITLE = "Breakout"
INTERACTIVE_ENV_KWARGS = {
    "render_mode": "rgb_array",
    "frameskip": 1,
    "repeat_action_probability": 0.0,
}

ACTION_LABELS: dict[int, str] = {
    0: "NOOP",
    1: "FIRE",
    2: "RIGHT",
    3: "LEFT",
}


class EnvironmentStartupError(RuntimeError):
    """Raised when the Gymnasium Atari environment cannot be created."""


class EnvLike(Protocol):
    action_space: Any
    metadata: dict[str, Any]

    def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        ...

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        ...

    def render(self) -> Any:
        ...

    def close(self) -> None:
        ...


class Policy(Protocol):
    def select_action(self, observation: Any, env: EnvLike) -> int:
        ...


class RandomPolicy:
    def select_action(self, observation: Any, env: EnvLike) -> int:
        return int(env.action_space.sample())


@dataclass
class SessionConfig:
    mode: str = "human"
    run_mode: str = "manual"
    step_limit: int = 1000
    episode_limit: int = 10
    test_episodes: int = 10
    seed: int = 42
    target_fps: int = 30
    game_speed: int = 30
    train_keyboard_takeover: bool = False


@dataclass
class SessionStats:
    total_steps: int = 0
    episode_steps: int = 0
    episodes: int = 0
    episode_reward: float = 0.0
    last_episode_reward: float = 0.0
    total_reward: float = 0.0
    average_reward: float = 0.0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    started_at: float = field(default_factory=time.monotonic)
    elapsed_seconds: float = 0.0

    def reset(self) -> None:
        self.total_steps = 0
        self.episode_steps = 0
        self.episodes = 0
        self.episode_reward = 0.0
        self.last_episode_reward = 0.0
        self.total_reward = 0.0
        self.average_reward = 0.0
        self.wins = 0
        self.losses = 0
        self.draws = 0
        self.started_at = time.monotonic()
        self.elapsed_seconds = 0.0

    def begin_episode(self) -> None:
        self.episode_steps = 0
        self.episode_reward = 0.0

    def record_step(self, reward: float) -> None:
        self.total_steps += 1
        self.episode_steps += 1
        self.episode_reward += reward
        self.total_reward += reward
        self.elapsed_seconds = time.monotonic() - self.started_at

    def finish_episode(self) -> None:
        self.episodes += 1
        self.last_episode_reward = self.episode_reward
        self.average_reward = self.total_reward / self.episodes
        if self.episode_reward > 0:
            self.wins += 1
        elif self.episode_reward < 0:
            self.losses += 1
        else:
            self.draws += 1

    def snapshot(self) -> dict[str, Any]:
        self.elapsed_seconds = time.monotonic() - self.started_at
        return {
            "total_steps": self.total_steps,
            "episode_steps": self.episode_steps,
            "episodes": self.episodes,
            "episode_reward": round(self.episode_reward, 4),
            "last_episode_reward": round(self.last_episode_reward, 4),
            "total_reward": round(self.total_reward, 4),
            "average_reward": round(self.average_reward, 4),
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
        }


def create_gym_env() -> EnvLike:
    try:
        import ale_py  # type: ignore
        import gymnasium as gym  # type: ignore

        if hasattr(gym, "register_envs"):
            gym.register_envs(ale_py)
        return gym.make(ENV_ID, **INTERACTIVE_ENV_KWARGS)
    except Exception as exc:  # pragma: no cover - depends on local Atari setup
        raise EnvironmentStartupError(
            f"Could not start Gymnasium {ENV_ID}. Install Atari support with "
            "`pip install -r requirements.txt` and ensure ALE ROMs are available."
        ) from exc


class AtariSession:
    def __init__(
        self,
        env_factory: Callable[[], EnvLike] = create_gym_env,
        policy: Policy | None = None,
    ) -> None:
        self.env_factory = env_factory
        self.policy = policy or RandomPolicy()
        self.config = SessionConfig()
        self.env: EnvLike | None = None
        self.observation: Any = None
        self.info: dict[str, Any] = {}
        self.stats = SessionStats()
        self.running = False
        self.done = False
        self.last_action = 0
        self.human_action = 0
        self.stop_reason: str | None = None
        self.last_error: str | None = None
        self.return_history: list[float] = []
        self.mean_episodic_return = 0.0
        self.env_status: dict[str, Any] = {
            "ready": False,
            "name": ENV_ID,
            "message": "Environment has not been started.",
        }

    def configure(
        self,
        *,
        mode: str | None = None,
        run_mode: str | None = None,
        step_limit: int | None = None,
        episode_limit: int | None = None,
        test_episodes: int | None = None,
        seed: int | None = None,
        target_fps: int | None = None,
        game_speed: int | None = None,
        train_keyboard_takeover: bool | None = None,
    ) -> dict[str, Any]:
        if mode is not None:
            self._validate_choice("mode", mode, {"human", "train", "test"})
            if mode != self.config.mode:
                self.reset_session_stats()
                self.running = False
                self.done = False
                self.stop_reason = "mode_changed"
            self.config.mode = mode
        if run_mode is not None:
            self._validate_choice(
                "run_mode",
                run_mode,
                {"manual", "infinite", "limited", "single", "plan"},
            )
            self.config.run_mode = run_mode
        if step_limit is not None:
            self.config.step_limit = max(1, int(step_limit))
        if episode_limit is not None:
            self.config.episode_limit = max(1, int(episode_limit))
        if test_episodes is not None:
            self.config.test_episodes = max(1, int(test_episodes))
        if seed is not None:
            self.config.seed = int(seed)
        if target_fps is not None:
            self.config.target_fps = min(60, max(1, int(target_fps)))
            self.config.game_speed = self.config.target_fps
        if game_speed is not None:
            self.config.game_speed = min(120, max(1, int(game_speed)))
            self.config.target_fps = self.config.game_speed
        if train_keyboard_takeover is not None:
            self.config.train_keyboard_takeover = bool(train_keyboard_takeover)
        return self.snapshot()

    def reset_session_stats(self) -> None:
        self.stats.reset()
        self.return_history = []
        self.mean_episodic_return = 0.0
        self.last_action = 0
        self.human_action = 0

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        self.stop_reason = None
        self.last_error = None
        self.running = False
        self.done = False
        try:
            self._ensure_env()
            assert self.env is not None
            self.observation, self.info = self.env.reset(seed=seed)
            self.stats.begin_episode()
            self.env_status = {
                "ready": True,
                "name": ENV_ID,
                "message": "Environment ready.",
                "render_fps": self.env.metadata.get("render_fps"),
            }
        except Exception as exc:
            self.env_status = {
                "ready": False,
                "name": ENV_ID,
                "message": str(exc),
            }
            self.last_error = str(exc)
        return self.snapshot()

    def start(self) -> dict[str, Any]:
        if self.env is None or self.done:
            self.reset(seed=self.config.seed)
        self.running = bool(self.env_status["ready"])
        self.stop_reason = None if self.running else "environment_error"
        return self.snapshot()

    def pause(self) -> dict[str, Any]:
        self.running = False
        self.stop_reason = "paused"
        return self.snapshot()

    def start_or_reset(self, seed: int | None = None) -> dict[str, Any]:
        if self.running:
            self.reset_session_stats()
            return self.reset(seed=seed if seed is not None else self.config.seed)
        return self.start()

    def set_human_action(self, action: int) -> dict[str, Any]:
        self.human_action = self._coerce_action(action)
        return self.snapshot()

    def step(self, action: int) -> dict[str, Any]:
        self._ensure_ready_for_step()
        assert self.env is not None
        action = self._coerce_action(action)
        self.last_action = action
        self.observation, reward, terminated, truncated, self.info = self.env.step(action)
        self.stats.record_step(float(reward))
        self.done = bool(terminated or truncated)
        if self.done:
            self.stats.finish_episode()
        return self.snapshot()

    def tick(self) -> dict[str, Any]:
        if not self.running:
            return self.snapshot()
        if self.done:
            self.reset(seed=None)
            self.running = True
        action = self._next_action()
        snapshot = self.step(action)
        self._apply_run_limits()
        return snapshot | {
            "running": self.running,
            "stop_reason": self.stop_reason,
        }

    def run_single_trial(self, seed: int | None = None) -> dict[str, Any]:
        return self._run_episode(seed if seed is not None else self.config.seed)

    def run_test_plan(self) -> dict[str, Any]:
        seeds = [self.config.seed + offset for offset in range(self.config.test_episodes)]
        results = [self._run_episode(seed) for seed in seeds]
        rewards = [result["reward"] for result in results]
        wins = sum(1 for reward in rewards if reward > 0)
        average_reward = sum(rewards) / len(rewards)
        self.return_history = [float(reward) for reward in rewards]
        self.mean_episodic_return = average_reward
        return {
            "episodes": len(results),
            "seeds": seeds,
            "average_reward": round(average_reward, 4),
            "mean_episodic_return": round(average_reward, 4),
            "return_history": [round(value, 4) for value in self.return_history],
            "win_rate": round(wins / len(results), 4),
            "verdict": "informational",
            "results": results,
        }

    def render_frame_data_url(self) -> str | None:
        if self.env is None or not self.env_status["ready"]:
            return None
        frame = self.env.render()
        return encode_frame_data_url(frame)

    def snapshot(self) -> dict[str, Any]:
        return {
            "mode": self.config.mode,
            "run_mode": self.config.run_mode,
            "running": self.running,
            "done": self.done,
            "stop_reason": self.stop_reason,
            "last_action": self.last_action,
            "human_action": self.human_action,
            "stats": self.stats.snapshot(),
            "config": {
                "step_limit": self.config.step_limit,
                "episode_limit": self.config.episode_limit,
                "test_episodes": self.config.test_episodes,
                "seed": self.config.seed,
                "target_fps": self.config.target_fps,
                "game_speed": self.config.game_speed,
                "train_keyboard_takeover": self.config.train_keyboard_takeover,
            },
            "test_metrics": self._test_metrics(),
            "actions": {str(key): value for key, value in ACTION_LABELS.items()},
            "env_status": self.env_status,
            "error": self.last_error,
        }

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
        self.env = None
        self.env_status = {
            "ready": False,
            "name": ENV_ID,
            "message": "Environment closed.",
        }

    def _ensure_env(self) -> None:
        if self.env is None:
            self.env = self.env_factory()

    def _ensure_ready_for_step(self) -> None:
        if self.env is None:
            self.reset(seed=self.config.seed)
        if not self.env_status["ready"] or self.env is None:
            raise EnvironmentStartupError(self.env_status["message"])

    def _next_action(self) -> int:
        if self.config.mode == "human":
            return self.human_action
        if self.config.mode == "train" and self.config.train_keyboard_takeover:
            return self.human_action
        assert self.env is not None
        return self.policy.select_action(self.observation, self.env)

    def _apply_run_limits(self) -> None:
        if self.config.run_mode != "limited":
            return
        if self.stats.total_steps >= self.config.step_limit:
            self.running = False
            self.stop_reason = "step_limit"
        if self.stats.episodes >= self.config.episode_limit:
            self.running = False
            self.stop_reason = "episode_limit"

    def _run_episode(self, seed: int) -> dict[str, Any]:
        self.reset(seed=seed)
        start_steps = self.stats.total_steps
        start_reward = self.stats.total_reward
        max_steps = max(self.config.step_limit, 1)
        while not self.done and self.stats.total_steps - start_steps < max_steps:
            self.step(self._next_action())
        reward = self.stats.total_reward - start_reward
        result = {
            "seed": seed,
            "steps": self.stats.total_steps - start_steps,
            "reward": round(reward, 4),
            "outcome": "win" if reward > 0 else "loss" if reward < 0 else "draw",
        }
        if self.config.mode == "test":
            self.return_history.append(float(result["reward"]))
            self.mean_episodic_return = sum(self.return_history) / len(self.return_history)
        return result

    def _test_metrics(self) -> dict[str, Any]:
        return {
            "mean_episodic_return": round(self.mean_episodic_return, 4),
            "return_history": [round(value, 4) for value in self.return_history],
            "episode_count": len(self.return_history),
        }

    @staticmethod
    def _validate_choice(name: str, value: str, allowed: set[str]) -> None:
        if value not in allowed:
            options = ", ".join(sorted(allowed))
            raise ValueError(f"Invalid {name}: {value}. Expected one of: {options}.")

    @staticmethod
    def _coerce_action(action: int) -> int:
        action = int(action)
        if action not in ACTION_LABELS:
            raise ValueError(f"Invalid {GAME_TITLE} action: {action}.")
        return action


def encode_frame_data_url(frame: Any) -> str:
    try:
        import numpy as np  # type: ignore
        from PIL import Image  # type: ignore
    except Exception as exc:  # pragma: no cover - dependency diagnostic path
        raise EnvironmentStartupError("Pillow and NumPy are required to encode frames.") from exc

    array = np.asarray(frame, dtype=np.uint8)
    image = Image.fromarray(array)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{payload}"
