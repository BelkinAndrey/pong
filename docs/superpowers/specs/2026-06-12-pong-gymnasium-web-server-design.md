# Pong Gymnasium Web Server Design

Date: 2026-06-12

## Goal

Create the first slice of a reinforcement learning research project for Atari Pong. The system must use a real Gymnasium environment as the source of truth for game state, rewards, termination, and rendered frames. The browser is only a control and visualization client.

## Scope

This first version provides a local Python server and a separate web frontend. It supports manual debugging, training-session control, and test-session control. Neural network configuration and training algorithms are intentionally reserved for later work, but the right side of the UI must leave space for those controls.

## Environment

The server creates `ALE/Pong-v5` through Gymnasium with `render_mode="rgb_array"`. Frames come from `env.render()` and are streamed to the browser for real-time display. The environment API remains the experiment authority: the server calls `reset()` and `step(action)`, records observations, rewards, `terminated`, `truncated`, and `info`, and derives statistics from those values.

If Gymnasium, Atari support, ALE, or Pong ROM data are missing, the server reports a clear diagnostic state to the UI instead of failing silently.

## Architecture

The project starts with this structure:

- `server.py`: local Python application server.
- `requirements.txt`: Python dependencies.
- `web/index.html`: application shell.
- `web/styles.css`: layout and visual styles.
- `web/app.js`: browser client, canvas rendering, keyboard input, session controls.
- `tests/`: focused Python tests for session logic and API behavior where practical.

The preferred server stack is FastAPI plus WebSocket. Static files are served from `web/`. WebSocket messages carry control commands from the browser to Python and send frame/status updates from Python to the browser.

## Session Modes

### Human

Human mode is for interactive debugging. The user controls the Pong action through the keyboard and can run:

- `Start`
- `Pause`
- `Reset`
- `Step`

Keyboard input maps to valid Pong actions. The mapping is displayed compactly in the UI, but the browser does not simulate physics or rewards.

### Train

Train mode runs the environment continuously under a baseline policy until real agents are added. The initial baseline policy is random action sampling, isolated behind a policy interface so future neural agents can replace it.

Train supports:

- `infinite`: run until the user pauses or resets.
- `limited`: run until a configured episode or step limit is reached.

The server records episode count, total steps, episode reward, average reward, wins/losses where inferable from episode reward, and elapsed time.

### Test

Test mode evaluates without learning. It supports:

- `single trial`: one episode, report reward, steps, outcome, and duration.
- `test plan`: a fixed evaluation batch using deterministic seeds.

The default test plan runs a configurable number of episodes with a fixed seed sequence. The verdict is based on average reward, win rate, and completion without runtime errors. Until a trained policy exists, the verdict can be informational rather than a claim of agent quality.

## Real-Time Visualization

The server emits rendered RGB frames at a capped target FPS suitable for real-time debugging. The browser decodes each frame and draws it to the left canvas without changing game state. The UI must remain responsive even when the environment is paused, reset, or reports an error.

For the first version, frame transport may use base64-encoded PNG frames for simplicity. If this becomes a bottleneck, the protocol can later move to binary WebSocket frames or shared video-style transport.

## Frontend Layout

The first viewport is the working application, not a landing page.

The left side contains the Pong canvas and concise runtime status. The right side contains session controls and a reserved area for future neural network and experiment settings. The visual style should be restrained and tool-like: dense enough for repeated research use, but clear for debugging.

## Error Handling

The server should surface:

- missing dependencies;
- missing Atari ROM support;
- environment creation failure;
- invalid actions or mode transitions;
- WebSocket disconnects.

The UI should show the current error and keep controls available where recovery is possible, especially `Reset` and reconnect.

## Testing

Tests focus on behavior that does not require live Atari execution:

- session configuration validation;
- mode transitions;
- statistics accumulation;
- action mapping;
- API/message handling boundaries.

Live Gymnasium smoke testing is performed separately because Atari dependencies and ROM availability may vary by machine.

## Non-Goals

This slice does not implement a neural network, RL training algorithm, checkpointing, experiment database, distributed runners, or final benchmark protocol. It creates the valid environment-control and visualization foundation that those features will use.
