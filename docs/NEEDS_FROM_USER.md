# Needs From User

## GitHub Repository Description & Topics (Manual on GitHub Web UI)
`gh` CLI is not installed on this machine, so repository metadata cannot be updated from the terminal. On https://github.com/sudhr-gitthub/hill-agri-advisor (gear icon next to **About**):
- **Description:** `Smart agriculture decision support for hilly regions (crop, irrigation, fertilizer)`
- **Topics:** `smart-agriculture`, `precision-agriculture`, `deep-q-learning`, `bilstm`, `shap`, `flask`, `hill-farming`

## GitHub Push Authentication
`git push -u origin main` timed out waiting for interactive GitHub sign-in (Git Credential Manager). Your Day 1 commit (`e32b061`) is saved locally on branch `main`. To push all commits to `https://github.com/sudhr-gitthub/hill-agri-advisor`, please sign in once in your terminal via:
```powershell
gh auth login
# or run: git push -u origin main
```
The project will keep committing locally and retrying `git push` at the end of each day.

## Git Identity (Optional)
Local `git config user.name` and `user.email` were empty, so a temporary local config (`HillAgri Student` / `student@example.com`) was set inside this repository only. To use your real GitHub name and email for future commits, run:
```powershell
git config user.name "Your Name"
git config user.email "your-email@example.com"
```
