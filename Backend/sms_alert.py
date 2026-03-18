"""
SMS Alert Module using Twilio
Sends SMS alerts when violence is detected.
"""

import os
from twilio.rest import Client


class SMSAlertManager:
    """Handles SMS alert sending using Twilio with intelligent threshold crossing detection."""
    
    def __init__(self, account_sid=None, auth_token=None, from_number=None):
        """
        Initialize SMS alert manager with Twilio credentials.
        
        Args:
            account_sid (str): Twilio Account SID
            auth_token (str): Twilio Auth Token
            from_number (str): Sender phone number
        """
        # Load from environment or use provided values
        self.account_sid = account_sid or os.getenv('TWILIO_ACCOUNT_SID')
        self.auth_token = auth_token or os.getenv('TWILIO_AUTH_TOKEN')
        self.from_number = from_number or os.getenv('TWILIO_PHONE_NUMBER')
        
        self.client = None
        self.alert_sent = False
        self.previous_score = 0.0  # Track previous score for threshold crossing detection
        self.in_alert_state = False  # Track if we're currently in alert state
        
        if self.account_sid and self.auth_token:
            try:
                self.client = Client(self.account_sid, self.auth_token)
                print("✓ Twilio client initialized successfully")
            except Exception as e:
                print(f"⚠ Failed to initialize Twilio client: {e}")
        else:
            print("⚠ Twilio credentials not found. SMS alerts will be disabled.")
            print("  Set TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, and TWILIO_PHONE_NUMBER")
    
    def send_sms(self, to_number, message="⚠ Violence detected in CCTV feed!"):
        """
        Send SMS alert (only once per session).
        
        Args:
            to_number (str): Recipient phone number
            message (str): Alert message to send
            
        Returns:
            bool: True if SMS sent successfully, False otherwise
        """
        # Ensure SMS is sent only once per session
        if self.alert_sent:
            print("ℹ SMS alert already sent in this session")
            return False
        
        if self.client is None:
            print("⚠ Twilio client not initialized. Cannot send SMS.")
            return False
        
        if not self.from_number:
            print("⚠ Sender phone number not configured. Cannot send SMS.")
            return False
        
        try:
            msg = self.client.messages.create(
                body=message,
                from_=self.from_number,
                to=to_number
            )
            print(f"✓ SMS sent successfully (SID: {msg.sid})")
            self.alert_sent = True
            return True
        except Exception as e:
            print(f"⚠ Failed to send SMS: {e}")
            return False
    
    def should_send_alert(self, current_score, threshold):
        """
        Smart alert detection: send SMS only when score crosses threshold from below.
        Prevents repeated SMS for continuous high scores.
        
        Args:
            current_score (float): Current violence detection score (0-1)
            threshold (float): Alert threshold value (0-1)
            
        Returns:
            bool: True if alert should be sent (threshold crossed from below), False otherwise
        """
        # No alert if already sent in this session
        if self.alert_sent:
            return False
        
        # Check if threshold is crossed from below (previous <= threshold and current > threshold)
        threshold_crossed = (self.previous_score <= threshold and current_score > threshold)
        
        # Update state
        self.previous_score = current_score
        
        # Update alert state
        if current_score > threshold:
            self.in_alert_state = True
        elif current_score <= threshold:
            self.in_alert_state = False
        
        if threshold_crossed:
            print(f"🚨 Threshold crossed from below! Previous: {self.previous_score:.4f} -> Current: {current_score:.4f} > {threshold}")
            return True
        
        return False
    
    def reset_alert_flag(self):
        """Reset the alert sent flag for a new session."""
        self.alert_sent = False
        print("ℹ Alert flag reset")


# Module-level convenience instance
_alert_manager = None


def initialize_sms(account_sid=None, auth_token=None, from_number=None):
    """Initialize the global SMS alert manager."""
    global _alert_manager
    _alert_manager = SMSAlertManager(account_sid, auth_token, from_number)
    return _alert_manager


def send_sms(to_number, message="⚠ Violence detected in CCTV feed!"):
    """Send SMS alert using the global alert manager."""
    if _alert_manager is None:
        initialize_sms()
    return _alert_manager.send_sms(to_number, message)


def should_send_alert(current_score, threshold):
    """
    Check if SMS alert should be sent (threshold crossing detection).
    
    Args:
        current_score (float): Current violence detection score (0-1)
        threshold (float): Alert threshold value (0-1)
        
    Returns:
        bool: True if alert should be sent
    """
    if _alert_manager is None:
        initialize_sms()
    return _alert_manager.should_send_alert(current_score, threshold)



def reset_alert():
    """Reset the alert sent flag."""
    if _alert_manager is None:
        initialize_sms()
    _alert_manager.reset_alert_flag()