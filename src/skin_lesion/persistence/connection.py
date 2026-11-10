from pathlib import Path


class SQLiteConnectionManager:
    def __init__(self, database_path: Path):
        self.database_path = Path(database_path)

    def get_connection(self):
        raise NotImplementedError

    def initialize_schema(self) -> None:
        raise NotImplementedError

    def transaction(self):
        raise NotImplementedError
