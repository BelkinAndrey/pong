# Breakout Gymnasium Lab

Local research playground for controlling and visualizing the Gymnasium Atari Breakout environment from a browser.

The Python server owns the Gymnasium environment. The browser only sends commands and renders frames received from the server.

## Features

- Gymnasium environment: `ALE/Breakout-v5`
- Real-time RGB frame visualization in the browser
- Human, train, and test modes
- Keyboard takeover for train mode
- Adjustable game speed
- Mean episodic return metric and chart for test runs
- Debug-friendly Atari settings:
  - `frameskip=1`
  - `repeat_action_probability=0.0`

## Setup

Create and activate your Python environment, then install dependencies:

```powershell
python -m pip install -r requirements.txt
```

If Atari ROMs are missing, install them with AutoROM according to the Gymnasium/ALE documentation for your local setup.

## Run

```powershell
python .\server.py
```

Open:

```text
http://127.0.0.1:8000
```

The server binds to `127.0.0.1:8000`.

## Controls

- `Left Arrow`: move paddle left
- `Right Arrow`: move paddle right
- `Space`: fire
- idle/no key: `NOOP`

## Modes

### Human

Manual control from the keyboard.

### Train

Runs the environment continuously. By default, actions come from the baseline random policy. Enable `Keyboard takeover` to send keyboard actions instead.

### Test

Runs evaluation episodes and displays the current mean episodic return plus a return-history chart.

## Project Structure

```text
server.py              FastAPI server and WebSocket endpoint
ponglab/session.py     Gymnasium environment/session logic
web/index.html         Browser UI
web/styles.css         Browser UI styles
web/app.js             Browser WebSocket client and rendering
requirements.txt       Python dependencies
```
