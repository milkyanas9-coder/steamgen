Riot Login - background sign-in CLI
===================================

HOW TO USE
----------
1. Double-click RiotLogin.cmd.
2. A console appears and asks you to choose your Riot credentials file.
   Windows Explorer's file picker opens automatically.
3. Select the .txt file containing the account list.
4. Wait for each account to finish. Press Enter to close the console.

The login runs in the background (hidden desktop), takes no focus, does not
move the mouse and submits at most once per account. Accounts are processed
one after another; a failure on one account does not stop the remaining
accounts. Each account has its own dedicated Chrome profile under:

  %LOCALAPPDATA%\steamgen\riot-profiles-native\<profile-id>

so sessions from different accounts do not collide. Run artifacts (screenshots
with credential fields redacted, summary.json) are saved per account under
"artifacts\runs\riot_gui\<timestamp>\account_01", "account_02", ... in the
repo. The console prints live stats after every account (Working, 2FA, Bad
credentials, Other) plus a final summary. Exit code is 0 only when every
account succeeded.

Chrome runs with a lean flag set (no extensions, sync, translate, component
updates, crash reporting or background services), and disposable caches
(Cache, Code Cache, GPU/shader caches, optimization-guide models, Crashpad)
are pruned from the dedicated profile after each run. Riot session cookies
and local storage are kept.

On first launch the app installs its own portable Chrome for Testing runtime
into "%LOCALAPPDATA%\steamgen\browser\chrome-win64" (about 160 MB, one-time
download; later launches reuse it). Before every account it also seeds that
account's dedicated profile Preferences / Local State with the lean settings
(password manager and autofill off, sync/sign-in off, translate off, metrics
off, clean-exit state) while preserving existing cookies and local storage.
If the download is unavailable, an installed Google Chrome is used as a
fallback. Set STEAMGEN_BROWSER_DIR to choose another runtime folder or
STEAMGEN_CHROME_PATH to force a specific chrome.exe.

The launcher caps the post-submit wait at 10 seconds and stops as soon as the
Riot session cookie appears, instead of always sleeping a fixed interval.
Wrong credentials are also detected as soon as Riot paints its inline error
message: the launcher reads the visible page text through Windows accessibility
(no CDP, no proxy, no TLS interception), then closes and reports the account as
bad credentials.

Credentials are filled in one atomic step through Chrome's accessibility
ValuePattern instead of being typed character by character. Passwords are not
placed on the Windows clipboard. If accessibility is unavailable, the launcher
falls back to fast keystrokes. Focus, click, polling and close delays were also
shortened.

You can also skip the picker by passing a file path:

  RiotLogin.cmd C:\path\to\accounts.txt

Requirements: Windows, an internet connection for the one-time portable
Chrome for Testing download (or Google Chrome in its standard install
location as a fallback), and the repo's Python environment (.venv) or
Python 3.12 on PATH.

CREDENTIALS FILE FORMAT
-----------------------
Create a small ASCII/UTF-8 .txt file with one account per line in
"username:password" form. Example:

  your_username_or_email:your_password
  second_account@example.com:second_password

Blank lines and lines starting with # are ignored. Everything before the first
colon is the username; the rest of the line is the password (so passwords may
contain colons). The file is read into memory only; the tool never displays,
logs or saves password values. Keep the file private and delete it if you do
not need it.

NOTES
-----
- Login only: this tool never creates Riot accounts.
- If Riot requires emailed-code verification for an account, that account
  stops with exit code 8 (no code is entered or bypassed) and the tool moves
  on to the next account.
- If an account's dedicated profile is already signed in, it reports success
  without submitting credentials for that account.
- "credentials.example.txt" is only a template, not a real account.
