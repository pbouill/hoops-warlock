#!/usr/bin/env python3
"""
Injury return date prediction model.
Predicts actual return dates from injury report text.

This model learns from historical injury data:
- Input: injury report text, player history, injury type
- Output: expected return date / days until return

Approach:
1. Parse injury reports into structured features
2. Train model to predict return timeline
3. Use predictions to adjust rosters at game time
"""

import re
import logging
from datetime import datetime, timedelta
from typing import Optional
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from hoops_warlock.injury_backfill import InjuryReport, init_injury_db
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

logger = logging.getLogger(__name__)

DB_URL = 'sqlite:///./app.db'
engine = create_engine(DB_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


class InjuryReturnModel:
    """Model to predict injury return dates from report text."""
    
    def __init__(self):
        self.text_vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
        self.scaler = StandardScaler()
        self.model = None
        self.feature_names = []
        
    def _extract_features(self, text: str) -> dict:
        """Extract features from injury report text."""
        features = {
            'text_length': len(text),
            'has_weeks': bool(re.search(r'\d+\s*weeks?', text.lower())),
            'has_days': bool(re.search(r'\d+\s*days?', text.lower())),
            'has_season': bool(re.search(r'season', text.lower())),
            'has_out': bool(re.search(r'\bout\b', text.lower())),
            'has_daytodate': bool(re.search(r'day-to-day|dtd', text.lower())),
            'has_probable': bool(re.search(r'probable', text.lower())),
            'has_questionable': bool(re.search(r'questionable', text.lower())),
            'has_rest': bool(re.search(r'\brest\b', text.lower())),
            'injury_keywords': 0,
        }
        
        # Count injury-related keywords
        injury_keywords = ['knee', 'ankle', 'hamstring', 'shoulder', 'back', 'wrist', 
                          'finger', 'toe', 'calf', 'thigh', 'groin', 'hip']
        for keyword in injury_keywords:
            if keyword in text.lower():
                features['injury_keywords'] += 1
        
        return features
    
    def _parse_duration(self, text: str) -> Optional[int]:
        """Parse duration from text (returns days)."""
        text_lower = text.lower()
        
        # Try weeks
        match = re.search(r'(\d+)-(\d+)\s*weeks?', text_lower)
        if match:
            return (int(match.group(1)) + int(match.group(2))) // 2 * 7
        
        match = re.search(r'(\d+)\s*weeks?', text_lower)
        if match:
            return int(match.group(1)) * 7
        
        # Try days
        match = re.search(r'(\d+)-(\d+)\s*days?', text_lower)
        if match:
            return (int(match.group(1)) + int(match.group(2))) // 2
        
        match = re.search(r'(\d+)\s*days?', text_lower)
        if match:
            return int(match.group(1))
        
        # Season ending
        if 'season' in text_lower:
            return 365
        
        return None
    
    def train(self):
        """Train the model on historical injury data."""
        logger.info('Training injury return model...')
        
        with SessionLocal() as session:
            injuries = session.query(InjuryReport).all()
            
            if not injuries:
                logger.warning('No injury data found for training')
                return
            
            # Prepare training data
            texts = [injury.raw_text for injury in injuries]
            durations = [self._parse_duration(injury.raw_text) for injury in injuries]
            
            # Filter out None durations
            valid_data = [(text, dur) for text, dur in zip(texts, durations) if dur is not None]
            
            if len(valid_data) < 10:
                logger.warning(f'Only {len(valid_data)} valid training samples, need at least 10')
                return
            
            texts, durations = zip(*valid_data)
            
            # Extract features
            feature_dicts = [self._extract_features(text) for text in texts]
            feature_names = list(feature_dicts[0].keys())
            self.feature_names = feature_names
            
            X = pd.DataFrame(feature_dicts)
            y = np.array(durations)
            
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Train model
            self.model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            self.model.fit(X_scaled, y)
            
            logger.info(f'Trained on {len(texts)} injury reports')
            logger.info(f'Features: {feature_names}')
    
    def predict(self, text: str) -> dict:
        """Predict return date from injury report text."""
        if self.model is None:
            raise RuntimeError('Model not trained')
        
        # Extract features
        features = self._extract_features(text)
        X = pd.DataFrame([features])
        X_scaled = self.scaler.transform(X)
        
        # Predict duration
        predicted_days = self.model.predict(X_scaled)[0]
        
        # Also try parsing directly
        parsed_days = self._parse_duration(text)
        
        return {
            'predicted_days': int(predicted_days),
            'parsed_days': parsed_days,
            'confidence': 0.8 if parsed_days else 0.6,
        }


def train_injury_model():
    """Train the injury return model."""
    init_injury_db()
    
    model = InjuryReturnModel()
    model.train()
    
    # Test predictions
    test_texts = [
        'Right knee soreness - Out for 2-3 weeks',
        'Left ankle sprain - Day-to-day',
        'Left hamstring strain - Out for 4-6 weeks',
        'Rest - Probable',
    ]
    
    print('\nTesting injury return predictions:')
    for text in test_texts:
        prediction = model.predict(text)
        print(f'  "{text}"')
        print(f'    Predicted: {prediction["predicted_days"]} days')
        print(f'    Parsed: {prediction["parsed_days"]} days')
        print(f'    Confidence: {prediction["confidence"]}')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    print('Injury Return Date Prediction Model')
    print('=' * 50)
    
    train_injury_model()