"""SQLAlchemy 2.0 ORM models matching backend/db/init.sql."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Engine(Base):
    __tablename__ = "engines"
    __table_args__ = (
        CheckConstraint("split IN ('train', 'test')", name="ck_engines_split"),
        CheckConstraint(
            "status IN ('healthy', 'warning', 'critical', 'unscored')",
            name="ck_engines_status",
        ),
        CheckConstraint("last_cycle >= 0", name="ck_engines_last_cycle"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    dataset: Mapped[str] = mapped_column(String(10), nullable=False)
    split: Mapped[str] = mapped_column(String(10), nullable=False)
    unit_id: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="unscored")
    last_cycle: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
    )


class SensorReading(Base):
    __tablename__ = "sensor_readings"
    __table_args__ = (
        UniqueConstraint("engine_id", "cycle", name="uq_sensor_readings_engine_cycle"),
        CheckConstraint("cycle >= 1", name="ck_sensor_readings_cycle"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    engine_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("engines.id", ondelete="CASCADE"), nullable=False
    )
    cycle: Mapped[int] = mapped_column(Integer, nullable=False)

    op1: Mapped[float | None] = mapped_column(Float, nullable=True)
    op2: Mapped[float | None] = mapped_column(Float, nullable=True)
    op3: Mapped[float | None] = mapped_column(Float, nullable=True)

    s1: Mapped[float | None] = mapped_column(Float, nullable=True)
    s2: Mapped[float | None] = mapped_column(Float, nullable=True)
    s3: Mapped[float | None] = mapped_column(Float, nullable=True)
    s4: Mapped[float | None] = mapped_column(Float, nullable=True)
    s5: Mapped[float | None] = mapped_column(Float, nullable=True)
    s6: Mapped[float | None] = mapped_column(Float, nullable=True)
    s7: Mapped[float | None] = mapped_column(Float, nullable=True)
    s8: Mapped[float | None] = mapped_column(Float, nullable=True)
    s9: Mapped[float | None] = mapped_column(Float, nullable=True)
    s10: Mapped[float | None] = mapped_column(Float, nullable=True)
    s11: Mapped[float | None] = mapped_column(Float, nullable=True)
    s12: Mapped[float | None] = mapped_column(Float, nullable=True)
    s13: Mapped[float | None] = mapped_column(Float, nullable=True)
    s14: Mapped[float | None] = mapped_column(Float, nullable=True)
    s15: Mapped[float | None] = mapped_column(Float, nullable=True)
    s16: Mapped[float | None] = mapped_column(Float, nullable=True)
    s17: Mapped[float | None] = mapped_column(Float, nullable=True)
    s18: Mapped[float | None] = mapped_column(Float, nullable=True)
    s19: Mapped[float | None] = mapped_column(Float, nullable=True)
    s20: Mapped[float | None] = mapped_column(Float, nullable=True)
    s21: Mapped[float | None] = mapped_column(Float, nullable=True)

    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
    )


Index(
    "idx_sensor_readings_engine_cycle_desc",
    SensorReading.engine_id,
    SensorReading.cycle.desc(),
)
