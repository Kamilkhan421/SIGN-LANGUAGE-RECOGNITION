from datetime import datetime, time
import pytz

class TimeValidator:
    def __init__(self, start_hour=18, end_hour=22, timezone='UTC'):
        """
        Initialize time validator
        
        Args:
            start_hour (int): Start hour (24-hour format)
            end_hour (int): End hour (24-hour format)
            timezone (str): Timezone string
        """
        self.start_hour = start_hour
        self.end_hour = end_hour
        self.timezone = pytz.timezone(timezone) if timezone != 'UTC' else pytz.UTC
    
    def is_operational_time(self):
        """Check if current time is within operational hours"""
        now = datetime.now(self.timezone)
        current_hour = now.hour
        
        if self.start_hour <= self.end_hour:
            # Normal case: 18-22 (6 PM to 10 PM)
            return self.start_hour <= current_hour < self.end_hour
        else:
            # Cross-midnight case: 22-6 (10 PM to 6 AM)
            return current_hour >= self.start_hour or current_hour < self.end_hour
    
    def get_current_time_str(self):
        """Get current time as formatted string"""
        now = datetime.now(self.timezone)
        return now.strftime("%H:%M:%S")
    
    def get_operational_status(self):
        """Get detailed operational status"""
        is_operational = self.is_operational_time()
        current_time = self.get_current_time_str()
        
        return {
            'is_operational': is_operational,
            'current_time': current_time,
            'operational_hours': f"{self.start_hour:02d}:00 - {self.end_hour:02d}:00",
            'status_message': "System Online" if is_operational else "System Offline"
        }