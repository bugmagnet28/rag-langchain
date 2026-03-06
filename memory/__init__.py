import uuid

def new_session() -> str:
    return str(uuid.uuid4())
