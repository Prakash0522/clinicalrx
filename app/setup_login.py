"""clinical Rx - add a sign-in page to the app.
  python setup_login.py               install login (once) and create the first user
  python setup_login.py --add-user    add a user or change a password
  python setup_login.py --remove-user NAME
  python setup_login.py --list-users
Originals are backed up to old/before_login/ before anything is changed."""
import os, sys, re, json, shutil, getpass

BACKEND, FRONTEND, LOGIN, USERS = 'ClinicalRx_Backend_vLLM.py', 'clinicalrx_frontend.html', 'clinicalrx_login.html', 'users.json'

def users():
    return json.load(open(USERS)) if os.path.exists(USERS) else {}

def save_users(u):
    json.dump(u, open(USERS, 'w'), indent=2); os.chmod(USERS, 0o600)

def add_user():
    from werkzeug.security import generate_password_hash
    u = users()
    name = input('New username: ').strip().lower()
    if not re.fullmatch(r'[a-z0-9._-]{3,32}', name):
        sys.exit('Username must be 3-32 characters: letters, numbers, . _ -')
    while True:
        p1 = getpass.getpass('Password (min 8 characters, not shown): ')
        p2 = getpass.getpass('Repeat password: ')
        if p1 != p2: print('Passwords do not match, try again.'); continue
        if len(p1) < 8: print('Too short, use at least 8 characters.'); continue
        break
    action = 'Password changed for' if name in u else 'Added user'
    u[name] = generate_password_hash(p1)
    save_users(u); print(f'{action}: {name}')

BLOCK = r'''

# ---- clinical Rx sign-in (added by setup_login.py) ----
import json as _json, secrets as _secrets, time as _time
from datetime import timedelta as _td
from flask import session as _session, redirect as _redirect, request as _request
from werkzeug.security import check_password_hash as _check
_SECRET_FILE = os.path.join(BASE_DIR, ".clinicalrx_secret")
if not os.path.exists(_SECRET_FILE):
    with open(_SECRET_FILE, "w") as _f: _f.write(_secrets.token_hex(32))
    os.chmod(_SECRET_FILE, 0o600)
app.secret_key = open(_SECRET_FILE).read().strip()
app.config.update(PERMANENT_SESSION_LIFETIME=_td(hours=8), SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")
_USERS_FILE = os.path.join(BASE_DIR, "users.json")
_fails = {}

def _load_users():
    try:
        return _json.load(open(_USERS_FILE))
    except (FileNotFoundError, ValueError):
        return {}

@app.before_request
def _require_login():
    if _request.path in ("/login", "/logout", "/favicon.ico") or _session.get("user"):
        return None
    if _request.path.startswith("/api/"):
        return jsonify({"error": "Please sign in again."}), 401
    return _redirect("/login")

@app.route("/login", methods=["GET", "POST"])
def login():
    err = ""
    if _request.method == "POST":
        ip = _request.remote_addr or "?"
        n, t = _fails.get(ip, (0, 0.0))
        if n >= 5 and _time.time() - t < 300:
            err = "Too many attempts. Please wait 5 minutes and try again."
        else:
            u = _request.form.get("username", "").strip().lower()
            p = _request.form.get("password", "")
            h = _load_users().get(u)
            if h and _check(h, p):
                _fails.pop(ip, None)
                _session.clear(); _session.permanent = True; _session["user"] = u
                return _redirect("/")
            _fails[ip] = (n + 1, _time.time())
            err = "Incorrect username or password."
    elif _session.get("user"):
        return _redirect("/")
    page = open(os.path.join(BASE_DIR, "clinicalrx_login.html"), encoding="utf-8").read()
    return page.replace("<!--ERROR-->", f'<div id="err">{err}</div>' if err else "")

@app.route("/logout")
def logout():
    _session.clear()
    return _redirect("/login")

@app.route("/api/me")
def me():
    return jsonify({"user": _session.get("user")})
# ---- end sign-in ----
'''

FRONT_EDITS = [
    ('</style>', '#topright{display:flex;flex-direction:column;align-items:flex-end;gap:4px}\n#userbox{font-size:12px;color:#6b7280}\n#logout{color:#30644e;margin-left:8px;text-decoration:none;font-weight:600}\n#logout:hover{text-decoration:underline}\n</style>'),
    ('<div id="hstatus"><div id="sdot"></div><span id="status-text">Checking...</span></div>',
     '<div id="topright"><div id="hstatus"><div id="sdot"></div><span id="status-text">Checking...</span></div><div id="userbox"><span id="username"></span><a href="/logout" id="logout">Sign out</a></div></div>'),
    ('    const data = await res.json();\n    hideTyping();',
     "    if (res.status === 401) { window.location = '/login'; return; }\n    const data = await res.json();\n    hideTyping();"),
    ("    const res  = await fetch(`${API_BASE}/api/health`);",
     "    const res  = await fetch(`${API_BASE}/api/health`);\n    if (res.status === 401) { window.location = '/login'; return; }"),
    ('checkHealth();\ngreet();',
     "fetch(`${API_BASE}/api/me`).then(r => r.json()).then(d => { if (d.user) document.getElementById('username').textContent = 'Signed in as ' + d.user; }).catch(() => {});\ncheckHealth();\ngreet();"),
]

def install():
    for f in (BACKEND, FRONTEND, LOGIN):
        if not os.path.exists(f): sys.exit(f'STOPPED: {f} not found in this folder. Nothing changed.')
    b = open(BACKEND, encoding='utf-8').read()
    fr = open(FRONTEND, encoding='utf-8').read()
    if 'clinical Rx sign-in' in b:
        print('Sign-in is already installed.')
    else:
        m = re.search(r'^app\s*=\s*Flask\([^\n]*\)[ \t]*\n(?:[^\n]*CORS\([^\n]*\)[ \t]*\n)?', b, re.M)
        if not m: sys.exit('STOPPED: could not find "app = Flask(...)" in the backend. Nothing changed.')
        missing = [a[:40] for a, _ in FRONT_EDITS if fr.count(a) != 1]
        if missing: sys.exit(f'STOPPED: frontend did not match at: {missing}. Nothing changed.')
        os.makedirs('old/before_login', exist_ok=True)
        shutil.copy(BACKEND, 'old/before_login/' + BACKEND); shutil.copy(FRONTEND, 'old/before_login/' + FRONTEND)
        b = b[:m.end()] + BLOCK + b[m.end():]
        for a, c in FRONT_EDITS: fr = fr.replace(a, c, 1)
        open(BACKEND, 'w', encoding='utf-8').write(b)
        open(FRONTEND, 'w', encoding='utf-8').write(fr)
        print('DONE: sign-in added. Backups in old/before_login/')
    if not users():
        print('\nCreate the first user account:')
        add_user()
    print('\nRestart the backend (Ctrl+C, then: python ClinicalRx_Backend_vLLM.py) and open the app link.')

if __name__ == '__main__':
    a = sys.argv[1:]
    if not a: install()
    elif a[0] == '--add-user': add_user()
    elif a[0] == '--remove-user' and len(a) > 1:
        u = users(); u.pop(a[1].lower(), None); save_users(u); print('Removed:', a[1])
    elif a[0] == '--list-users': print('\n'.join(users()) or '(no users)')
    else: print(__doc__)
