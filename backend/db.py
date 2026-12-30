import os
from datetime import datetime, timezone
from dotenv import load_dotenv
from sqlalchemy import (
    Column as C,
    Table,
    MetaData,
    Integer,
    String,
    Boolean,
    DateTime,
    ForeignKey,
    LargeBinary,
    JSON,
    Text,
    Float,
    UniqueConstraint,
    create_engine,
    event,
)
from sqlalchemy.dialects.mysql import LONGBLOB

load_dotenv()
engine = create_engine(
    os.getenv("DATABASE_URL", "sqlite:///./cardiosense.db"), pool_pre_ping=True
)
if engine.dialect.name == "sqlite":

    @event.listens_for(engine, "connect")
    def enable_fk(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")


def now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


schema = MetaData()


def timestamp():
    return C("created", DateTime, default=now, nullable=False)


def owner():
    return C(
        "user_id",
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )


def linked():
    return C(
        "record_id", ForeignKey("recordings.id", ondelete="CASCADE"), primary_key=True
    )


users = Table(
    "users",
    schema,
    C("id", Integer, primary_key=True),
    C("email", String(254), unique=True, nullable=False),
    C("password", String(255), nullable=False),
    timestamp(),
)
sessions = Table(
    "sessions",
    schema,
    C("id", String(64), primary_key=True),
    owner(),
    C("csrf", String(64), nullable=False),
    C("expires", DateTime, nullable=False),
    timestamp(),
)
records = Table(
    "recordings",
    schema,
    C("id", Integer, primary_key=True),
    owner(),
    timestamp(),
    C("nonce", String(32), nullable=False),
    C("audio", LargeBinary().with_variant(LONGBLOB(), "mysql")),
    C("mime", String(60)),
    UniqueConstraint("user_id", "nonce"),
)
consents = Table(
    "consent",
    schema,
    linked(),
    C("analysis", Boolean),
    C("retain_audio", Boolean),
    timestamp(),
)
analyses = Table(
    "analyses",
    schema,
    linked(),
    C("bpm", Float),
    C("quality", String(16)),
    C("reason", Text),
    C("duration", Float),
    C("model", String(90)),
    C("graph", JSON),
)
notes = Table("symptom_notes", schema, linked(), C("note", Text))
versions = Table(
    "model_versions",
    schema,
    C("id", String(90), primary_key=True),
    C("metrics", JSON),
    timestamp(),
)
chats = Table(
    "chat_history",
    schema,
    C("id", Integer, primary_key=True),
    owner(),
    C("question", Text),
    C("answer", Text),
    timestamp(),
)
