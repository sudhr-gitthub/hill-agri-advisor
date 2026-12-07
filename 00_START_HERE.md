# START HERE — how to run this project with the Antigravity CLI

## What is in this folder
| File | Purpose |
|---|---|
| `AGENTS.md` | Permanent rules and project context. The CLI reads it at the start of every session. |
| `prompts/day1.md` ... `day6.md` | One prompt per day. Each ends with "open the next day's prompt", so the work chains automatically. |

## One-time setup (about 10 minutes, you do this by hand)
1. Create a folder, for example `D:\hill-agri-advisor`.
2. Copy `AGENTS.md` into it, and the `prompts` folder into it.
3. Install Python 3.12 if you do not have it. In PowerShell: `winget install -e --id Python.Python.3.12`. Then close and reopen PowerShell.
4. Install Git for Windows if needed: `winget install -e --id Git.Git`. On the first push, a browser window will ask you to sign in to GitHub as `sudhr-gitthub`. Do that once. Never paste a password or token into the CLI.
5. Open the folder in a terminal and start the Antigravity CLI there.

## The only message you need to paste
```
Read AGENTS.md completely. Then execute prompts/day1.md fully, task by task, following every rule in AGENTS.md. Verify after every task. When Day 1 passes its acceptance checks, continue straight to prompts/day2.md, and keep going through day6.md without waiting for me. If you need something from me, write it in docs/NEEDS_FROM_USER.md and continue with other work.
```

## If the CLI stops, hits a limit, or you restart it
```
Read AGENTS.md and PROGRESS.md and the newest file in docs/daily_logs. Continue from the first unchecked task, then carry on through the remaining day prompts.
```

## GitHub
At the end of every day the CLI commits and pushes to https://github.com/sudhr-gitthub/hill-agri-advisor and writes the commit hash in that day's log. If a push fails, the reason is in `docs/NEEDS_FROM_USER.md`. Fix the login and the next day's push will send everything.

## Things to check yourself (2 minutes a day)
- Open `docs/NEEDS_FROM_USER.md`. If the dataset download failed, the file will tell you exactly what to download.
- Open `docs/daily_logs/` and `docs/notes/`. The logs are `.txt` for your guide, and the notes are `.docx` for you to copy by hand.
- Read the `dayN_notes.docx` once. Your guide will probably ask you to explain the work in a viva, and the notes are written so you can.

## Honest points to keep in mind
- The logs use the real date and time of the work. If the CLI finishes all 6 days quickly, the logs will show that. Do not change the dates, because your guide may check them.
- Part of the data is synthetic (the hill crops, the terrain columns, the 7-day weather windows, the simulator). It is labelled that way everywhere. This is acceptable and the reviewers asked for exactly this kind of preliminary result, but it must be stated in the paper and in the viva.
- If the DQN or Bi-LSTM does not beat a simpler baseline, the project reports that honestly. A true negative result with a good explanation is better than a number that cannot be defended.
- Many colleges require you to mention AI tool use in the project report. Check your college's rule and your guide's expectation.
