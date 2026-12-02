# LLM Studio Frontend Design Plan

Following the frontend-design skill process: plan → review → build → critique.

## Subject & Brief
- **Product**: LLM Studio - an LLM engineering platform with chat interface
- **Audience**: SDE-1 recruiters, ML engineers, technical interviewers
- **Primary job**: Chat interface with model selection, conversation history, streaming responses

## Design Principles (from skill)
1. **Technical authenticity** - grounded in ML/engineering vernacular (terminals, code, model weights)
2. **Restraint** - one bold element, everything else quiet and disciplined
3. **Content-first** - real content, no lorem ipsum
4. **Structure = information** - visual devices encode meaning, not decoration
5. **Avoid AI-generated tells** - no warm cream/terracotta, no near-black/acid-green, no SaaS-card kit, no template chrome

---

## Color Palette (6 named tokens)

Grounded in technical/ML world: deep technical blues, terminal green accents, sophisticated neutrals with hue bias.

### Light Theme
```css
:root {
  --bg: #0d1117;           /* Deep charcoal - not pure black */
  --bg-elevated: #161b22;  /* Slightly lighter for cards/panels */
  --bg-hover: #21262d;     /* Hover state */
  --fg: #e6edf3;           /* Primary text - slightly off-white */
  --fg-muted: #8b949e;     /* Muted text */
  --fg-subtle: #6e7681;    /* Subtle text (timestamps, hints) */
  --border: #30363d;       /* Borders/dividers */
  --accent: #58a6ff;       /* Technical blue - VS Code / GitHub accent */
  --accent-hover: #79c0ff; /* Lighter on hover */
  --accent-muted: #1f6feb; /* For backgrounds */
  --success: #3fb950;      /* Terminal green - streaming indicator */
  --error: #f85149;        /* Error red */
  --warning: #d29922;      /* Warning amber */
  
  /* Typography */
  --font-ui: 'JetBrains Mono', 'Fira Code', 'SF Mono', monospace;
  --font-text: 'IBM Plex Sans', system-ui, -apple-system, sans-serif;
  
  /* Spacing */
  --space-1: 4px;
  --space-2: 8px;
  --space-3: 12px;
  --space-4: 16px;
  --space-5: 24px;
  --space-6: 32px;
  
  /* Radius */
  --radius-sm: 4px;
  --radius-md: 8px;
  --radius-lg: 12px;
  
  /* Shadow */
  --shadow-sm: 0 1px 2px rgba(0,0,0,0.3);
  --shadow-md: 0 4px 8px rgba(0,0,0,0.4);
  --shadow-lg: 0 8px 24px rgba(0,0,0,0.5);
}
```

### Dark Theme (default - this IS the dark theme)
The above IS the default. For light theme (explicit opt-in):

```css
@media (prefers-color-scheme: light) {
  :root:not([data-theme="dark"]) {
    --bg: #ffffff;
    --bg-elevated: #f6f8fa;
    --bg-hover: #eceff1;
    --fg: #1f2328;
    --fg-muted: #656d76;
    --fg-subtle: #8b949e;
    --border: #d0d7de;
    --accent: #0969da;
    --accent-hover: #0550ae;
    --accent-muted: #d2e3fc;
    --success: #2da44e;
    --error: #cf222e;
    --warning: #9a6700;
  }
}

:root[data-theme="light"] {
  --bg: #ffffff;
  --bg-elevated: #f6f8fa;
  --bg-hover: #eceff1;
  --fg: #1f2328;
  --fg-muted: #656d76;
  --fg-subtle: #8b949e;
  --border: #d0d7de;
  --accent: #0969da;
  --accent-hover: #0550ae;
  --accent-muted: #d2e3fc;
  --success: #2da44e;
  --error: #cf222e;
  --warning: #9a6700;
}
```

---

## Typography

**Display/UI Font**: `JetBrains Mono` - technical, monospace, used for:
- Model names, parameter counts
- Code blocks
- Technical labels
- Token counts

**Body Font**: `IBM Plex Sans` - clean, readable, distinctive but not flashy
- All UI text, messages, buttons, inputs

**Type Scale**:
- `--text-xs`: 11px / 1.4 (labels, timestamps)
- `--text-sm`: 13px / 1.5 (body, messages)
- `--text-base`: 14px / 1.5 (primary UI)
- `--text-lg`: 16px / 1.5 (headings, titles)
- `--text-xl`: 20px / 1.4 (page titles)
- `--text-2xl`: 28px / 1.3 (hero - not used here)

**Weights**:
- Regular: 400
- Medium: 500 (buttons, emphasis)
- SemiBold: 600 (headings)

---

## Layout Concept

```
┌─────────────────────────────────────────────────────────────┐
│ Sidebar (260px)                    Main Chat Area (flex-1)  │
│ ┌─────────────────────┐           ┌─────────────────────┐   │
│ │  [+] New chat       │           │ LLM Studio  [Model ▼]│   │
│ ├─────────────────────┤           ├─────────────────────┤   │
│ │ 💬 Binary search    │           │                     │   │
│ │    2h ago           │           │   Welcome message   │   │
│ ├─────────────────────┤           │   + example prompts │   │
│ │ 💬 Quantum computing│           │                     │   │
│ │    Yesterday        │           ├─────────────────────┤   │
│ ├─────────────────────┤           │  [Type message...]  │   │
│ │ 💬 Neural networks  │           │  [Send]    [Stop]   │   │
│ │    Just now         │           └─────────────────────┘   │
│ └─────────────────────┘                                       │
└─────────────────────────────────────────────────────────────┘
```

**Key layout decisions:**
- Sidebar fixed width, collapsible on mobile (< 768px)
- Chat area: flex column, messages scroll, composer fixed bottom
- Model selector in header - prominent but not overwhelming
- No card kit - messages are the content, not wrapped in identical cards
- Sidebar items use subtle hover, no borders between

---

## Principles Applied

1. **Hero = Chat interface** - opens with the conversation, not a marketing hero
2. **One bold element** - the streaming response with terminal-green cursor
3. **Quiet surroundings** - sidebar, header, composer are subdued
4. **Technical vernacular** - "550M params", "temp 0.7", "tokens: 128"
5. **Motion answers action** - typing indicator pulses, stop button appears on generation
6. **Real content** - mock conversations about binary search, quantum, neural nets

---

## Avoiding Defaults Check

| Default Tell | Our Choice |
|--------------|------------|
| Warm cream + terracotta | Deep charcoal + technical blue |
| Near-black + acid green | Deep charcoal + terminal green (semantic, not accent) |
| SaaS card kit | Messages as content blocks, no wrapper cards |
| ALL-CAPS eyebrow labels | None - labels are sentence case |
| Middle dot meta strings | Colon separators: "2h ago" not "2h · ago" |
| Em-dash labels | None |
| Tinted near-black | Real colors with hue bias |
| Monospace for all labels | Monospace only for technical data |
| → arrows on buttons | No arrows - action is clear from label |

---

## Implementation Notes

1. Replace `global.css` with design tokens above
2. Update component styles to use tokens
3. Load fonts from Google Fonts: JetBrains Mono + IBM Plex Sans
3. Dark-first design (default), light theme on explicit opt-in
4. Sidebar collapses on mobile
5. Streaming response shows terminal-green block cursor
6. Model selector: technical blue accent, parameter count in monospace
7. Composer: subtle border, technical blue focus ring
8. Code blocks: elevated background, monospace font
9. Messages: no card wrapper, just content with subtle role indicator