Riot Login - background sign-in CLI
===================================

HOW TO USE
----------
1. Double-click RiotLogin.cmd.
2. A console appears and asks you to choose your Riot account credentials
   file. Windows Explorer's file picker opens automatically.
3. Select the .txt file containing the credentials.
4. Wait a few seconds for the result. Press Enter to close the console.

The login runs in the background (hidden desktop), takes no focus, does not
move the mouse and submits at most once. The Riot session is stored in the
dedicated profile at:

  %LOCALAPPDATA%\steamgen\riot-profile-native

Run artifacts (screenshots with credential fields redacted, summary.json) are
saved in the "artifacts\runs\riot_gui\<timestamp>" folder in the repo.

You can also skip the picker by passing a file path:

  RiotLogin.cmd C:\path\to\credentials.txt

Requirements: Windows, Google Chrome in its standard install location, and
the repo's Python environment (.venv) or Python 3.12 on PATH.

CREDENTIALS FILE FORMAT
-----------------------
Create a small ASCII/UTF-8 .txt file, for example "my-riot.txt". Either of
these formats works:

  RIOT_USER=your_username_or_email
  RIOT_PASS=your_password

or simply two lines (username first, then password):

  your_username_or_email
  your_password

Blank lines and lines starting with # are ignored. The file is read into
memory only; the tool never displays, logs or saves the values. Keep the file
private and delete it if you do not need it.

NOTES
-----
- Login only: this tool never creates Riot accounts.
- If Riot requires emailed-code verification, the tool stops with exit code 8
  and does not enter or bypass a code.
- If the dedicated profile is already signed in, it reports success without
  submitting credentials.
- "credentials.example.txt" is only a template, not a real account.
