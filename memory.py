import sqlite3

db = sqlite3.connect("memory.db", check_same_thread=False)
db.execute("CREATE TABLE IF NOT EXISTS chats(id INTEGER PRIMARY KEY, user_id TEXT, role TEXT, content TEXT)")
db.execute("CREATE TABLE IF NOT EXISTS facts(user_id TEXT, fact TEXT, UNIQUE(user_id, fact))")

# Upgrade databases created with the old global UNIQUE(fact) constraint.
fact_indexes = db.execute("PRAGMA index_list(facts)").fetchall()
has_per_user_unique = any(
    unique and [row[2] for row in db.execute(f"PRAGMA index_info('{index_name}')").fetchall()]
    == ["user_id", "fact"]
    for _, index_name, unique, *_ in fact_indexes
)
if not has_per_user_unique:
    db.execute("BEGIN")
    db.execute("CREATE TABLE facts_new(user_id TEXT, fact TEXT, UNIQUE(user_id, fact))")
    db.execute("INSERT OR IGNORE INTO facts_new(user_id, fact) SELECT user_id, fact FROM facts")
    db.execute("DROP TABLE facts")
    db.execute("ALTER TABLE facts_new RENAME TO facts")
db.commit()

def save_msg(uid, role, content):
    db.execute("INSERT INTO chats(user_id, role, content) VALUES (?,?,?)", (uid, role, content))
    db.commit()

def load_msgs(uid):
    rows = db.execute("SELECT role, content FROM chats WHERE user_id=? ORDER BY id", (uid,)).fetchall()
    return [{"role": r, "content": c} for r, c in rows]

def clear_msgs(uid):
    db.execute("DELETE FROM chats WHERE user_id=?", (uid,)); db.commit()

def save_fact(uid, fact):
    db.execute("INSERT OR IGNORE INTO facts VALUES (?,?)", (uid, fact)); db.commit()

def load_facts(uid):
    return [r[0] for r in db.execute("SELECT fact FROM facts WHERE user_id=?", (uid,))]

def replace_msgs(uid, msgs):
    db.execute("DELETE FROM chats WHERE user_id=?", (uid,))
    db.executemany("INSERT INTO chats(user_id, role, content) VALUES (?,?,?)",
                   [(uid, m["role"], m["content"]) for m in msgs])
    db.commit()

def clear_facts(uid):
    db.execute("DELETE FROM facts WHERE user_id=?", (uid,)); db.commit()

def delete_fact(uid, fact):
    db.execute("DELETE FROM facts WHERE user_id=? AND fact=?", (uid, fact))
    db.commit()
