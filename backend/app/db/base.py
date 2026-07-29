# Import the SQLAlchemy Base class from base_class.py
from app.db.base_class import Base  # noqa

# Import all models here so Alembic and SQLAlchemy discover them
from app.models.garment import Garment  # noqa
from app.models.outfit import ChatMessage, Outfit  # noqa
# Add any other model imports below (e.g. User, Task, Generation)
