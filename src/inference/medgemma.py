"""
MedGemma integration client.

Passes anemia detection results to MedGemma reasoning engine
for clinical decision support.

Supports:
- HTTP API (primary)
- File-based JSON (fallback for graceful degradation)
"""

import json
from datetime import datetime
from typing import Optional, Dict, Any
from pathlib import Path


class MedGemmaClient:
    """
    Client for MedGemma reasoning engine integration.
    
    Passes anemia probability as metadata feature to MedGemma
    for clinical reasoning and decision support.
    
    Args:
        endpoint: MedGemma API endpoint URL (default: localhost:8080)
        timeout: Request timeout in seconds (default: 30)
    
    Example:
        >>> client = MedGemmaClient()
        >>> result = client.analyze_patient(
        ...     image_path='nail.jpg',
        ...     anemia_probability=0.75,
        ...     threshold=0.35,
        ...     prediction=1
        ... )
        >>> print(result['status'])
    """
    
    def __init__(
        self,
        endpoint: str = "http://localhost:8080/v1/chat/completions",
        timeout: int = 30
    ):
        self.endpoint = endpoint
        self.timeout = timeout
    
    def analyze_patient(
        self,
        image_path: str,
        anemia_probability: float,
        threshold: float,
        prediction: int,
        confidence: str = 'medium',
        patient_context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Send anemia analysis results to MedGemma.
        
        Args:
            image_path: Path to the nail image file
            anemia_probability: Probability from model (0.0-1.0)
            threshold: Decision threshold used
            prediction: Binary prediction (0=normal, 1=anemic)
            confidence: Confidence level ('high', 'medium', 'low')
            patient_context: Optional patient demographics, history
        
        Returns:
            dict with:
                - 'status': 'success', 'saved', or 'error'
                - 'response': MedGemma response (if HTTP success)
                - 'path': File path (if saved)
                - 'error_message': Error description (if error)
        """
        # Build payload
        payload = self._build_payload(
            image_path=image_path,
            anemia_probability=anemia_probability,
            threshold=threshold,
            prediction=prediction,
            confidence=confidence,
            patient_context=patient_context
        )
        
        # Try HTTP first
        result = self._send_via_http(payload)
        
        # If HTTP fails, fallback to file
        if result['status'] == 'error':
            file_result = self._save_to_file(payload)
            return file_result
        
        return result
    
    def _build_payload(
        self,
        image_path: str,
        anemia_probability: float,
        threshold: float,
        prediction: int,
        confidence: str,
        patient_context: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Build the JSON payload for MedGemma."""
        risk_level = "high" if anemia_probability >= 0.7 else ("moderate" if anemia_probability >= 0.3 else "low")
        
        return {
            "model": "medgemma-27b",
            "timestamp": datetime.now().isoformat(),
            "anemia_analysis": {
                "image_path": str(image_path),
                "probability": round(anemia_probability, 4),
                "prediction": prediction,
                "prediction_label": "anemic" if prediction == 1 else "normal",
                "threshold": round(threshold, 4),
                "confidence": confidence,
                "risk_level": risk_level
            },
            "patient_context": patient_context or {},
            "messages": [
                {
                    "role": "system",
                    "content": "You are a clinical decision support assistant specializing in anemia screening from nail pallor analysis."
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"""
Analyze this nail image for signs of anemia.

Automated Analysis Results:
- Anemia Probability: {anemia_probability:.2%}
- Assessment: {"LIKELY ANEMIC - recommend further testing" if prediction == 1 else "LIKELY NORMAL - continue monitoring"}
- Confidence: {confidence}
- Risk Level: {risk_level}

Decision Threshold: {threshold:.2%} (tuned for 100% recall)

Patient Context: {json.dumps(patient_context) if patient_context else "Not provided"}

Please provide:
1. Clinical interpretation of these results
2. Recommended follow-up actions
3. Risk factors to consider
"""
                        }
                    ]
                }
            ]
        }
    
    def _send_via_http(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Send via HTTP API.
        
        Returns:
            {'status': 'success'/'error', ...}
        """
        try:
            import requests
            
            response = requests.post(
                self.endpoint,
                json=payload,
                timeout=self.timeout,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                return {
                    'status': 'success',
                    'response': response.json(),
                    'http_status': response.status_code
                }
            else:
                return {
                    'status': 'error',
                    'error_message': f"HTTP {response.status_code}: {response.text[:200]}",
                    'http_status': response.status_code
                }
                
        except ImportError:
            return {
                'status': 'error',
                'error_message': 'requests library not installed. Install with: pip install requests'
            }
        except requests.exceptions.Timeout:
            return {
                'status': 'error',
                'error_message': f'Request timed out after {self.timeout} seconds'
            }
        except requests.exceptions.ConnectionError as e:
            return {
                'status': 'error',
                'error_message': f'Connection error: {str(e)[:100]}'
            }
        except Exception as e:
            return {
                'status': 'error',
                'error_message': f'Unexpected error: {str(e)[:100]}'
            }
    
    def _save_to_file(
        self,
        payload: Dict[str, Any],
        output_dir: str = "output/medgemma"
    ) -> Dict[str, Any]:
        """
        Fallback: Save JSON for manual processing.
        
        Returns:
            {'status': 'saved', 'path': ...}
        """
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"anemia_analysis_{timestamp}.json"
            file_path = output_path / filename
            
            with open(file_path, 'w') as f:
                json.dump(payload, f, indent=2)
            
            return {
                'status': 'saved',
                'path': str(file_path),
                'message': 'MedGemma unavailable. Analysis saved for manual processing.'
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'error_message': f'Failed to save file: {str(e)}'
            }
    
    def __repr__(self) -> str:
        return f"MedGemmaClient(endpoint='{self.endpoint}', timeout={self.timeout})"
