"""
Speech Threat Detection Model
Speech-to-Text with threat keyword detection for English and Sinhala
Detects threatening verbal content and profanity
"""

import numpy as np
import speech_recognition as sr
from vosk import Model, KaldiRecognizer
import json
import re
from typing import Dict, List, Optional, Tuple
import logging
import os
import wave

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SpeechThreatDetector:
    """Speech-to-text with threat keyword detection"""
    
    def __init__(self, config: Dict):
        """
        Initialize speech threat detector
        
        Args:
            config: Dictionary containing model configuration
        """
        self.config = config
        self.languages = config.get('languages', ['en', 'si'])
        self.threat_keywords = config.get('threat_keywords', {})
        self.confidence_threshold = config.get('confidence_threshold', 0.7)
        self.profanity_detection = config.get('profanity_detection', True)
        
        # Initialize speech recognizer
        self.recognizer = sr.Recognizer()
        
        # Vosk models for offline recognition
        self.vosk_models = {}
        
        # Profanity word lists
        self.profanity_words = self._load_profanity_lists()
        
        logger.info(f"Initialized SpeechThreatDetector for languages: {self.languages}")
    
    def _load_profanity_lists(self) -> Dict[str, List[str]]:
        """
        Load profanity word lists for different languages
        
        Returns:
            Dictionary of profanity words by language
        """
        profanity = {
            'en': [
                'fuck', 'shit', 'damn', 'bitch', 'bastard', 'ass', 'hell',
                'crap', 'piss', 'dick', 'cock', 'pussy', 'slut', 'whore'
            ],
            'si': [
                'හුත්ත', 'පකෝ', 'හුකන්න', 'බල්ලෝ'
            ]
        }
        return profanity
    
    def load_vosk_model(self, language: str, model_path: str):
        """
        Load Vosk model for offline speech recognition
        
        Args:
            language: Language code ('en', 'si')
            model_path: Path to Vosk model directory
        """
        try:
            if os.path.exists(model_path):
                self.vosk_models[language] = Model(model_path)
                logger.info(f"Loaded Vosk model for {language} from {model_path}")
            else:
                logger.warning(f"Vosk model not found at {model_path}")
        except Exception as e:
            logger.error(f"Error loading Vosk model: {e}")
    
    def transcribe_audio(self, audio_data: np.ndarray, 
                        sample_rate: int = 16000,
                        language: str = 'en') -> Dict:
        """
        Transcribe audio to text using speech recognition
        
        Args:
            audio_data: Audio signal array
            sample_rate: Sample rate of audio
            language: Language code
            
        Returns:
            Dictionary with transcription and confidence
        """
        try:
            # Convert numpy array to audio data
            audio_bytes = (audio_data * 32767).astype(np.int16).tobytes()
            
            # Try Vosk first (offline)
            if language in self.vosk_models:
                result = self._transcribe_with_vosk(
                    audio_bytes, sample_rate, language
                )
                if result['text']:
                    return result
            
            # Fallback to Google Speech Recognition (online)
            result = self._transcribe_with_google(audio_data, sample_rate, language)
            return result
            
        except Exception as e:
            logger.error(f"Error transcribing audio: {e}")
            return {'text': '', 'confidence': 0.0}
    
    def _transcribe_with_vosk(self, audio_bytes: bytes, 
                              sample_rate: int, 
                              language: str) -> Dict:
        """
        Transcribe using Vosk (offline)
        
        Args:
            audio_bytes: Audio data in bytes
            sample_rate: Sample rate
            language: Language code
            
        Returns:
            Transcription result
        """
        try:
            rec = KaldiRecognizer(self.vosk_models[language], sample_rate)
            rec.AcceptWaveform(audio_bytes)
            result = json.loads(rec.FinalResult())
            
            return {
                'text': result.get('text', ''),
                'confidence': result.get('confidence', 0.0),
                'method': 'vosk'
            }
        except Exception as e:
            logger.error(f"Vosk transcription error: {e}")
            return {'text': '', 'confidence': 0.0}
    
    def _transcribe_with_google(self, audio_data: np.ndarray,
                                sample_rate: int,
                                language: str) -> Dict:
        """
        Transcribe using Google Speech Recognition (online)
        
        Args:
            audio_data: Audio signal array
            sample_rate: Sample rate
            language: Language code
            
        Returns:
            Transcription result
        """
        try:
            # Convert to AudioData format
            audio_bytes = (audio_data * 32767).astype(np.int16).tobytes()
            audio = sr.AudioData(audio_bytes, sample_rate, 2)
            
            # Map language codes
            lang_map = {'en': 'en-US', 'si': 'si-LK'}
            lang_code = lang_map.get(language, 'en-US')
            
            # Recognize
            text = self.recognizer.recognize_google(audio, language=lang_code)
            
            return {
                'text': text,
                'confidence': 0.9,  # Google doesn't provide confidence
                'method': 'google'
            }
        except sr.UnknownValueError:
            logger.warning("Speech not understood")
            return {'text': '', 'confidence': 0.0}
        except sr.RequestError as e:
            logger.error(f"Google API error: {e}")
            return {'text': '', 'confidence': 0.0}

    def detect_threats(self, text: str, language: str = 'en') -> Dict:
        """
        Detect threats in transcribed text

        Args:
            text: Transcribed text
            language: Language code

        Returns:
            Dictionary with threat detection results
        """
        if not text:
            return {
                'is_threat': False,
                'threat_type': None,
                'matched_keywords': [],
                'profanity_detected': False,
                'severity': 'none'
            }

        text_lower = text.lower()
        matched_keywords = []
        profanity_detected = False

        # Check for threat keywords
        threat_keywords = self.threat_keywords.get(
            'english' if language == 'en' else 'sinhala', []
        )

        for keyword in threat_keywords:
            if keyword.lower() in text_lower:
                matched_keywords.append(keyword)

        # Check for profanity
        if self.profanity_detection:
            profanity_list = self.profanity_words.get(language, [])
            for word in profanity_list:
                if word.lower() in text_lower:
                    profanity_detected = True
                    break

        # Determine threat level
        is_threat = len(matched_keywords) > 0

        # Severity assessment
        severity = 'none'
        if profanity_detected and not is_threat:
            severity = 'low'
        elif is_threat and len(matched_keywords) == 1:
            severity = 'medium'
        elif is_threat and len(matched_keywords) > 1:
            severity = 'high'

        # Determine threat type
        threat_type = None
        if is_threat:
            # Categorize based on keywords
            violence_keywords = ['kill', 'hurt', 'attack', 'shoot', 'මරනවා', 'තුවාල', 'ප්‍රහාරය']
            weapon_keywords = ['weapon', 'gun', 'knife', 'bomb', 'ආයුධ']

            if any(kw in matched_keywords for kw in violence_keywords):
                threat_type = 'violence'
            elif any(kw in matched_keywords for kw in weapon_keywords):
                threat_type = 'weapon'
            else:
                threat_type = 'general'

        return {
            'is_threat': is_threat,
            'threat_type': threat_type,
            'matched_keywords': matched_keywords,
            'profanity_detected': profanity_detected,
            'severity': severity,
            'text': text
        }

    def analyze_audio(self, audio_data: np.ndarray,
                     sample_rate: int = 16000,
                     language: str = 'en') -> Dict:
        """
        Complete analysis: transcribe and detect threats

        Args:
            audio_data: Audio signal array
            sample_rate: Sample rate
            language: Language code

        Returns:
            Complete analysis results
        """
        # Transcribe audio
        transcription = self.transcribe_audio(audio_data, sample_rate, language)

        # Skip if confidence too low
        if transcription['confidence'] < self.confidence_threshold:
            logger.info(f"Low confidence transcription: {transcription['confidence']}")
            return {
                'transcription': transcription,
                'threat_analysis': {
                    'is_threat': False,
                    'threat_type': None,
                    'matched_keywords': [],
                    'profanity_detected': False,
                    'severity': 'none'
                },
                'confidence': transcription['confidence']
            }

        # Detect threats
        threat_analysis = self.detect_threats(transcription['text'], language)

        result = {
            'transcription': transcription,
            'threat_analysis': threat_analysis,
            'confidence': transcription['confidence'],
            'language': language
        }

        if threat_analysis['is_threat']:
            logger.warning(f"THREAT DETECTED: {threat_analysis}")

        return result

    def detect_language(self, text: str) -> str:
        """
        Simple language detection based on character set

        Args:
            text: Input text

        Returns:
            Language code ('en' or 'si')
        """
        # Check for Sinhala Unicode range
        sinhala_pattern = re.compile(r'[\u0D80-\u0DFF]')

        if sinhala_pattern.search(text):
            return 'si'
        return 'en'

    def add_threat_keyword(self, keyword: str, language: str = 'en'):
        """
        Add a new threat keyword

        Args:
            keyword: Keyword to add
            language: Language code
        """
        lang_key = 'english' if language == 'en' else 'sinhala'

        if lang_key not in self.threat_keywords:
            self.threat_keywords[lang_key] = []

        if keyword not in self.threat_keywords[lang_key]:
            self.threat_keywords[lang_key].append(keyword)
            logger.info(f"Added threat keyword: {keyword} ({language})")

    def remove_threat_keyword(self, keyword: str, language: str = 'en'):
        """
        Remove a threat keyword

        Args:
            keyword: Keyword to remove
            language: Language code
        """
        lang_key = 'english' if language == 'en' else 'sinhala'

        if lang_key in self.threat_keywords and keyword in self.threat_keywords[lang_key]:
            self.threat_keywords[lang_key].remove(keyword)
            logger.info(f"Removed threat keyword: {keyword} ({language})")

    def get_threat_keywords(self) -> Dict[str, List[str]]:
        """
        Get all threat keywords

        Returns:
            Dictionary of threat keywords by language
        """
        return self.threat_keywords

