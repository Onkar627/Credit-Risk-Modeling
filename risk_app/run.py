"""Local entry point. Use --live only with model bundles you trained yourself."""

import argparse
import json
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    loan_amnt: float = Field(ge=1000, le=35000)
    annual_inc: float = Field(gt=0)
    dti: float = Field(ge=0, le=100)
    fico_range_low: int = Field(ge=660, le=845, multiple_of=5)
    emp_length: str
    home_ownership: str
    purpose: str
    delinq_2yrs: int = Field(ge=0)
    inq_last_6mths: int = Field(ge=0)
    open_acc: int = Field(ge=0)
    total_acc: int = Field(ge=0)
    revol_bal: float = Field(ge=0)
    revol_util: float = Field(ge=0)
    pub_rec: int = Field(ge=0)
    int_rate: float = Field(gt=0, le=100)

    @model_validator(mode="after")
    def accounts(self):
        if self.open_acc > self.total_acc:
            raise ValueError("Open accounts cannot exceed total accounts.")
        return self


def create_app(live=False, root=ROOT):
    api = FastAPI(title="Credit Risk Explorer", version="1.0")
    api.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
    engine = None
    if live:
        from scoring import Scoring

        engine = Scoring(root)
        report = engine.portfolio()
    else:
        report = json.loads((HERE / "snapshot.json").read_text())

    @api.get("/api/portfolio")
    def portfolio():
        return report

    @api.post("/api/simulate")
    def simulate(example: Example):
        if engine is None:
            raise HTTPException(409, "Start with --live to score synthetic examples.")
        values = example.model_dump()
        for name, categories in report["categories"].items():
            if values[name] not in categories:
                raise HTTPException(422, f"Choose a known category for {name}.")
        return engine.simulate(values)

    api.mount("/", StaticFiles(directory=HERE / "public", html=True), name="ui")
    return api


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use trusted local models and DuckDB.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.live:
        print("Reading 2014 data and evaluating your two saved models…")
    try:
        app = create_app(args.live)
    except (FileNotFoundError, ValueError, ImportError, OSError) as exc:
        parser.exit(1, f"Startup failed: {exc}\nSee README.md for setup. Omit --live for the snapshot.\n")
    uvicorn.run(app, host="127.0.0.1", port=args.port)
