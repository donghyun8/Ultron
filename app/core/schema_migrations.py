from sqlalchemy import text


SQLITE_COLUMNS = {
    "face_samples": {
        "aux_feature_profile_json": "TEXT",
    },
    "recognition_logs": {
        "aux_feature_check_json": "TEXT",
    },
}


def ensure_sqlite_columns(engine) -> None:
    if engine.dialect.name != "sqlite":
        return

    with engine.begin() as connection:
        for table_name, columns in SQLITE_COLUMNS.items():
            existing = {
                row[1]
                for row in connection.execute(text(f"PRAGMA table_info({table_name})"))
            }
            for column_name, column_type in columns.items():
                if column_name in existing:
                    continue
                connection.execute(
                    text(
                        f"ALTER TABLE {table_name} "
                        f"ADD COLUMN {column_name} {column_type}"
                    )
                )
