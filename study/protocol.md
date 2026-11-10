# Session protocol

How every pilot and study session is run, so that all participants get the same
conditions

## Before the first study session

1. The pilot is done and its fixes are merged; `main` is tagged `study-v1`
2. No code changes between the first and the last study session
3. `ls data` shows no `responses` folder: the study starts with no answers recorded

## Setting up, 10 minutes before each session

1. Laptop plugged in, Do Not Disturb on, other apps closed
2. In the repository: `git switch main && git pull`, then `git describe --tags` shows
   `study-v1`
3. `source .venv/bin/activate`
4. Start the app: `python -m review` for the study, `python -m review --pilot` for the
   pilot (pilot answers go to `data/pilot/`, study answers to `data/responses/`)
5. Open http://127.0.0.1:5050 in a private browser window, full screen

## With the participant

1. The participant reads and signs the consent form (`study/consent.md`); signed forms are
   kept apart from the data
2. Read the briefing (`study/briefing.md`) word for word
3. Questions before starting are answered only about how the task and the page work,
   never about what to look for
4. The participant types their name on the start page; the app assigns the next free ID
5. Note the start time. During the session the researcher does not look at the screen or
   comment; questions about the page are answered, questions about a proposal are not
6. After the last trial the app asks the closing question; the participant answers it in
   the app
7. Note the end time and thank the participant

## After each session

1. Stop the app with Ctrl+C
2. Check the answers: the participant's ID has 32 rows in `responses.csv` (2 practice, 30
   trials) and one row in `closing.csv`
3. Copy the whole output folder (`data/responses/`, or `data/pilot/` after a pilot) to the
   private backup location
4. Log the session in `notes/sessions.md`: date, participant ID, start and end time,
   anything unusual. Never the name

## Data

1. `participants.csv` links names to IDs. It stays on this laptop and in the private
   backup, never in git, the thesis or any shared place
2. Responses and closing answers carry only the ID
3. A participant who asks for their data to be removed: look up their ID in
   `participants.csv` and delete that ID's rows from all three files