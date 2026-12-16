# Action Protocol

The harness exposes **11 tools**. Policies do not produce these tools directly;
they produce a `CanonicalAction` and an `ActionAdapter` converts it to the
harness wire format.

This document is the single source of truth for that mapping.

## Harness tools

From `gga.protocol`, mirrored in `gga_agent/actions/tools.py`:

| Tool        | Params                                                       |
| ----------- | ------------------------------------------------------------ |
| `click`     | `x: int`, `y: int`, `button?: "left" \| "right" \| "middle"` |
| `move`      | `x: int`, `y: int`                                           |
| `drag`      | `x: int`, `y: int`, `x2: int`, `y2: int`, `button?: "left" \| "right" \| "middle"` |
| `scroll`    | `x: int`, `y: int`, `dy: int`, `dx?: int`                                          |
| `press_key` | `key: str`, `hold_ms?: int`                                                        |
| `hold_keys` | `keys: list[str]`, `duration_ms?: int`                       |
| `key_down`  | `key: str`                                                   |
| `key_up`    | `key: str`                                                   |
| `wait`      | `duration_ms: int`                                           |
| `sequence`  | `steps: list[{delay_ms, tool, params}]`, `duration_ms?: int` |
| `skip`      | none                                                         |

Named keys are the printable characters plus the set in
`gga_agent.actions.tools.NAMED_KEYS` (`ArrowLeft`, `ArrowRight`, `ArrowUp`,
`ArrowDown`, `Space`, `Enter`, `Escape`, `Tab`, `Backspace`, `Shift`,
`Control`, `Alt`, `Meta`).

## Canonical action

`gga_agent.actions.base.CanonicalAction` (frozen dataclass):

```python
CanonicalAction(
    intent="click",       # one of the 11 intents + "noop"
    x=100, y=200,
    end_x=None, end_y=None,
    keys=(),
    duration_ms=None,
    steps=(),
    meta={},
)
```
