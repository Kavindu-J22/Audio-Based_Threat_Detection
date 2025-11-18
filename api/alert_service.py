"""
Alert Service for Laravel Dashboard Integration
Sends threat detection alerts to web dashboard via REST API
"""

import requests
import json
import time
from datetime import datetime
from typing import Dict, Optional
import logging
import os
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AlertService:
    """Service for sending alerts to Laravel dashboard"""
    
    def __init__(self, config: Dict):
        """
        Initialize alert service
        
        Args:
            config: Alert configuration dictionary
        """
        self.api_endpoint = config.get('api_endpoint', 'http://localhost:8000/api/threats')
        self.api_key = os.getenv('API_KEY', config.get('api_key', ''))
        self.retry_attempts = config.get('retry_attempts', 3)
        self.retry_delay = config.get('retry_delay', 2)
        self.alert_cooldown = config.get('alert_cooldown', 10)
        
        # Track last alert time per threat type
        self.last_alert_time = defaultdict(lambda: datetime.min)
        
        # Alert queue for failed sends
        self.failed_alerts = []
        
        logger.info(f"Initialized AlertService with endpoint: {self.api_endpoint}")
    
    def send_alert(self, alert_data: Dict) -> bool:
        """
        Send alert to Laravel dashboard
        
        Args:
            alert_data: Alert information dictionary
            
        Returns:
            True if alert sent successfully
        """
        # Check cooldown
        threat_type = alert_data.get('threat_type', 'unknown')
        current_time = datetime.now()
        
        time_since_last = (current_time - self.last_alert_time[threat_type]).seconds
        
        if time_since_last < self.alert_cooldown:
            logger.info(f"Alert cooldown active for {threat_type}. Skipping.")
            return False
        
        # Prepare payload
        payload = {
            'timestamp': alert_data.get('timestamp', datetime.now().isoformat()),
            'threat_type': threat_type,
            'confidence': alert_data.get('confidence', 0.0),
            'severity': self._calculate_severity(alert_data),
            'location': alert_data.get('location', 'Unknown'),
            'device_id': alert_data.get('device_id', 'default'),
            'details': json.dumps(alert_data.get('details', {}))
        }
        
        # Send with retry logic
        success = self._send_with_retry(payload)
        
        if success:
            self.last_alert_time[threat_type] = current_time
            logger.info(f"Alert sent successfully: {threat_type}")
        else:
            self.failed_alerts.append(payload)
            logger.error(f"Failed to send alert: {threat_type}")
        
        return success
    
    def _send_with_retry(self, payload: Dict) -> bool:
        """
        Send alert with retry logic
        
        Args:
            payload: Alert payload
            
        Returns:
            True if successful
        """
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.api_key}',
            'Accept': 'application/json'
        }
        
        for attempt in range(self.retry_attempts):
            try:
                response = requests.post(
                    self.api_endpoint,
                    json=payload,
                    headers=headers,
                    timeout=10
                )
                
                if response.status_code in [200, 201]:
                    logger.info(f"Alert sent successfully (attempt {attempt + 1})")
                    return True
                else:
                    logger.warning(f"Alert send failed with status {response.status_code}: {response.text}")
                
            except requests.exceptions.RequestException as e:
                logger.error(f"Request error (attempt {attempt + 1}): {e}")
            
            # Wait before retry
            if attempt < self.retry_attempts - 1:
                time.sleep(self.retry_delay)
        
        return False
    
    def _calculate_severity(self, alert_data: Dict) -> str:
        """
        Calculate alert severity
        
        Args:
            alert_data: Alert data
            
        Returns:
            Severity level: 'low', 'medium', 'high', 'critical'
        """
        confidence = alert_data.get('confidence', 0.0)
        threat_type = alert_data.get('threat_type', '')
        details = alert_data.get('details', {})
        
        # High confidence threats
        if confidence > 0.9:
            return 'critical'
        
        # Speech threats with specific keywords
        if threat_type == 'speech':
            threat_analysis = details.get('threat_analysis', {})
            if threat_analysis.get('threat_type') == 'weapon':
                return 'critical'
            elif threat_analysis.get('threat_type') == 'violence':
                return 'high'
        
        # Non-speech threats
        if threat_type == 'non_speech':
            threat_class = details.get('class', '')
            if threat_class in ['screaming', 'glass_breaking']:
                return 'high'
            elif threat_class in ['shouting', 'banging']:
                return 'medium'
        
        # Default based on confidence
        if confidence > 0.8:
            return 'high'
        elif confidence > 0.6:
            return 'medium'
        else:
            return 'low'
    
    def retry_failed_alerts(self) -> int:
        """
        Retry sending failed alerts
        
        Returns:
            Number of successfully sent alerts
        """
        if not self.failed_alerts:
            return 0
        
        logger.info(f"Retrying {len(self.failed_alerts)} failed alerts...")
        
        successful = 0
        remaining_failed = []
        
        for payload in self.failed_alerts:
            if self._send_with_retry(payload):
                successful += 1
            else:
                remaining_failed.append(payload)
        
        self.failed_alerts = remaining_failed
        
        logger.info(f"Successfully sent {successful} alerts, {len(remaining_failed)} still failed")
        return successful
    
    def get_alert_stats(self) -> Dict:
        """
        Get alert statistics
        
        Returns:
            Dictionary with alert statistics
        """
        return {
            'failed_alerts_count': len(self.failed_alerts),
            'last_alert_times': {
                threat_type: timestamp.isoformat()
                for threat_type, timestamp in self.last_alert_time.items()
            }
        }

