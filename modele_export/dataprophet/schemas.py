from pydantic import BaseModel, Field
from typing import Optional
from typing import Literal 
from pydantic import BaseModel

class CustomerFeatures(BaseModel):
    genre_bota: str
    espece: str
    stadededeveloppement: str

    hauteurarbre: Optional[float] = Field(None, ge=0)

    typenature: Optional[str] = None

    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)


class PredictionResponse(BaseModel):
    prediction: float
    # label: str

class HelpData(BaseModel):
    genre_bota: str
    espece: str
    stadededeveloppement: str
    hauteurarbre: float | None = None
    typenature: str | None = None
    latitude: float
    longitude: float

    label_correct: Literal["recent", "ancien"]