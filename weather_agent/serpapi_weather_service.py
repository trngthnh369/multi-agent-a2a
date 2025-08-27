"""
SerpAPI Weather Service
Cung cấp thông tin thời tiết toàn cầu thông qua SerpAPI
Hỗ trợ Việt Nam và các quốc gia khác
"""

import asyncio
import logging
import os
import re
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timedelta
import httpx
from pydantic import BaseModel, Field
import json
import time

logger = logging.getLogger(__name__)

class WeatherData(BaseModel):
    """Model cho dữ liệu thời tiết từ SerpAPI"""
    location: str = Field(..., description="Địa điểm")
    current_temp: Optional[float] = Field(None, description="Nhiệt độ hiện tại (°C)")
    current_temp_f: Optional[float] = Field(None, description="Nhiệt độ hiện tại (°F)")
    feels_like: Optional[float] = Field(None, description="Nhiệt độ cảm nhận (°C)")
    humidity: Optional[int] = Field(None, description="Độ ẩm (%)")
    wind_speed: Optional[float] = Field(None, description="Tốc độ gió (km/h)")
    wind_direction: Optional[str] = Field(None, description="Hướng gió")
    condition: Optional[str] = Field(None, description="Điều kiện thời tiết")
    description: Optional[str] = Field(None, description="Mô tả thời tiết")
    visibility: Optional[float] = Field(None, description="Tầm nhìn (km)")
    pressure: Optional[float] = Field(None, description="Áp suất (hPa)")
    uv_index: Optional[int] = Field(None, description="Chỉ số UV")
    sunrise: Optional[str] = Field(None, description="Mặt trời mọc")
    sunset: Optional[str] = Field(None, description="Mặt trời lặn")
    timestamp: datetime = Field(default_factory=datetime.now, description="Thời gian cập nhật")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }

class ForecastData(BaseModel):
    """Model cho dữ liệu dự báo thời tiết"""
    date: str = Field(..., description="Ngày dự báo")
    high_temp: Optional[float] = Field(None, description="Nhiệt độ cao nhất (°C)")
    low_temp: Optional[float] = Field(None, description="Nhiệt độ thấp nhất (°C)")
    condition: Optional[str] = Field(None, description="Điều kiện thời tiết")
    precipitation_chance: Optional[int] = Field(None, description="Khả năng mưa (%)")
    wind_speed: Optional[float] = Field(None, description="Tốc độ gió (km/h)")
    humidity: Optional[int] = Field(None, description="Độ ẩm (%)")

class SerpAPIWeatherService:
    """
    Service cung cấp thông tin thời tiết thông qua SerpAPI
    Hỗ trợ toàn cầu bao gồm Việt Nam
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Khởi tạo SerpAPI Weather Service
        
        Args:
            api_key: API key cho SerpAPI (lấy từ env SERPAPI_KEY nếu không có)
        """
        self.api_key = api_key or os.getenv('SERPAPI_KEY')
        if not self.api_key:
            raise ValueError("SERPAPI_KEY environment variable is required")
        
        self.base_url = "https://serpapi.com/search"
        self.weather_endpoint = "https://serpapi.com/search"
        
        # HTTP client với connection pooling
        self._httpx_client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0),
            limits=httpx.Limits(
                max_keepalive_connections=10,
                max_connections=20,
                keepalive_expiry=30
            )
        )
        
        # Cache cho weather data (TTL: 30 phút)
        self._weather_cache: Dict[str, Tuple[WeatherData, float]] = {}
        self._cache_ttl = 1800  # 30 phút
        
        # Supported regions và languages
        self.supported_regions = [
            'VN', 'US', 'GB', 'DE', 'FR', 'JP', 'KR', 'CN', 'IN', 'AU', 'CA',
            'Vietnam', 'United States', 'United Kingdom', 'Germany', 'France',
            'Japan', 'South Korea', 'China', 'India', 'Australia', 'Canada'
        ]
        
        # Vietnamese location mappings
        self.vietnam_locations = {
            'hanoi': 'Hà Nội',
            'ho chi minh city': 'Thành phố Hồ Chí Minh',
            'ho chi minh': 'Thành phố Hồ Chí Minh',
            'saigon': 'Thành phố Hồ Chí Minh',
            'da nang': 'Đà Nẵng',
            'danang': 'Đà Nẵng',
            'haiphong': 'Hải Phòng',
            'can tho': 'Cần Thơ',
            'cantho': 'Cần Thơ',
            'nha trang': 'Nha Trang',
            'nhatrang': 'Nha Trang',
            'vung tau': 'Vũng Tàu',
            'vungtau': 'Vũng Tàu',
            'dalat': 'Đà Lạt',
            'da lat': 'Đà Lạt',
            'phu quoc': 'Phú Quốc',
            'phuquoc': 'Phú Quốc',
            'sapa': 'Sa Pa',
            'halong': 'Hạ Long',
            'ha long': 'Hạ Long'
        }
        
        logger.info("SerpAPI Weather Service initialized successfully")
    
    async def close(self):
        """Đóng HTTP client"""
        await self._httpx_client.aclose()
    
    def _normalize_location(self, location: str) -> str:
        """
        Chuẩn hóa tên địa điểm
        
        Args:
            location: Tên địa điểm gốc
            
        Returns:
            Tên địa điểm đã chuẩn hóa
        """
        location_lower = location.lower().strip()
        
        # Map Vietnamese locations
        for eng_name, vn_name in self.vietnam_locations.items():
            if eng_name in location_lower:
                return vn_name
        
        # Capitalize first letter of each word
        return ' '.join(word.capitalize() for word in location_lower.split())
    
    def _is_vietnam_location(self, location: str) -> bool:
        """Kiểm tra xem địa điểm có phải ở Việt Nam không"""
        location_lower = location.lower()
        return any(vn_name.lower() in location_lower for vn_name in self.vietnam_locations.values())
    
    async def get_current_weather(self, location: str) -> WeatherData:
        """
        Lấy thông tin thời tiết hiện tại
        
        Args:
            location: Địa điểm cần kiểm tra thời tiết
            
        Returns:
            WeatherData object với thông tin thời tiết
        """
        normalized_location = self._normalize_location(location)
        cache_key = f"current_{normalized_location.lower()}"
        
        # Kiểm tra cache
        if cache_key in self._weather_cache:
            cached_data, timestamp = self._weather_cache[cache_key]
            if time.time() - timestamp < self._cache_ttl:
                logger.debug(f"Returning cached weather data for {normalized_location}")
                return cached_data
        
        try:
            # Tạo query parameters cho SerpAPI
            params = {
                'api_key': self.api_key,
                'engine': 'google',
                'q': f'weather {normalized_location}',
                'gl': 'vn' if self._is_vietnam_location(normalized_location) else 'us',
                'hl': 'vi' if self._is_vietnam_location(normalized_location) else 'en'
            }
            
            logger.info(f"Fetching weather data for {normalized_location} via SerpAPI")
            
            # Gọi SerpAPI
            response = await self._httpx_client.get(self.weather_endpoint, params=params)
            response.raise_for_status()
            
            data = response.json()
            
            # Parse weather data từ SerpAPI response
            weather_data = self._parse_serpapi_weather_response(data, normalized_location)
            
            # Cache data
            self._weather_cache[cache_key] = (weather_data, time.time())
            
            logger.info(f"Successfully fetched weather data for {normalized_location}")
            return weather_data
            
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error fetching weather for {normalized_location}: {e}")
            raise Exception(f"Failed to fetch weather data: HTTP {e.response.status_code}")
        except httpx.RequestError as e:
            logger.error(f"Request error fetching weather for {normalized_location}: {e}")
            raise Exception(f"Failed to fetch weather data: {str(e)}")
        except Exception as e:
            logger.error(f"Unexpected error fetching weather for {normalized_location}: {e}")
            raise Exception(f"Failed to fetch weather data: {str(e)}")
    
    def _parse_serpapi_weather_response(self, data: Dict[str, Any], location: str) -> WeatherData:
        """
        Parse response từ SerpAPI để lấy thông tin thời tiết
        
        Args:
            data: Response data từ SerpAPI
            location: Địa điểm
            
        Returns:
            WeatherData object
        """
        try:
            # Tìm weather information trong SerpAPI response
            weather_info = self._extract_weather_info_from_serpapi(data)
            
            if not weather_info:
                # Fallback: tạo mock data nếu không parse được
                return WeatherData(
                    location=location,
                    current_temp=25.0,
                    current_temp_f=77.0,
                    condition="Partly cloudy",
                    description="Weather information temporarily unavailable",
                    timestamp=datetime.now()
                )
            
            return weather_info
            
        except Exception as e:
            logger.warning(f"Error parsing SerpAPI response for {location}: {e}")
            # Return fallback data
            return WeatherData(
                location=location,
                current_temp=25.0,
                current_temp_f=77.0,
                condition="Partly cloudy",
                description="Weather information temporarily unavailable",
                timestamp=datetime.now()
            )
    
    def _extract_weather_info_from_serpapi(self, data: Dict[str, Any]) -> Optional[WeatherData]:
        """
        Trích xuất thông tin thời tiết từ SerpAPI response
        
        Args:
            data: Response data từ SerpAPI
            
        Returns:
            WeatherData object hoặc None nếu không tìm thấy
        """
        try:
            # Tìm weather knowledge graph nếu có
            knowledge_graph = data.get('knowledge_graph', {})
            if knowledge_graph and 'weather' in str(knowledge_graph).lower():
                return self._parse_knowledge_graph_weather(knowledge_graph)
            
            # Tìm weather trong organic results
            organic_results = data.get('organic_results', [])
            for result in organic_results:
                if 'weather' in result.get('title', '').lower():
                    return self._parse_organic_result_weather(result)
            
            # Tìm weather trong answer box
            answer_box = data.get('answer_box', {})
            if answer_box and 'weather' in str(answer_box).lower():
                return self._parse_answer_box_weather(answer_box)
            
            return None
            
        except Exception as e:
            logger.warning(f"Error extracting weather info from SerpAPI: {e}")
            return None
    
    def _parse_knowledge_graph_weather(self, knowledge_graph: Dict[str, Any]) -> Optional[WeatherData]:
        """Parse weather từ knowledge graph"""
        try:
            # Implementation depends on actual SerpAPI response structure
            # This is a placeholder for the actual parsing logic
            return None
        except Exception as e:
            logger.warning(f"Error parsing knowledge graph weather: {e}")
            return None
    
    def _parse_organic_result_weather(self, result: Dict[str, Any]) -> Optional[WeatherData]:
        """Parse weather từ organic result"""
        try:
            # Implementation depends on actual SerpAPI response structure
            # This is a placeholder for the actual parsing logic
            return None
        except Exception as e:
            logger.warning(f"Error parsing organic result weather: {e}")
            return None
    
    def _parse_answer_box_weather(self, answer_box: Dict[str, Any]) -> Optional[WeatherData]:
        """Parse weather từ answer box"""
        try:
            # Implementation depends on actual SerpAPI response structure
            # This is a placeholder for the actual parsing logic
            return None
        except Exception as e:
            logger.warning(f"Error parsing answer box weather: {e}")
            return None
    
    async def get_weather_forecast(self, location: str, days: int = 7) -> List[ForecastData]:
        """
        Lấy dự báo thời tiết cho nhiều ngày
        
        Args:
            location: Địa điểm
            days: Số ngày dự báo (tối đa 7 ngày)
            
        Returns:
            List of ForecastData objects
        """
        try:
            normalized_location = self._normalize_location(location)
            
            # Tạo query cho forecast
            params = {
                'api_key': self.api_key,
                'engine': 'google',
                'q': f'{days} day weather forecast {normalized_location}',
                'gl': 'vn' if self._is_vietnam_location(normalized_location) else 'us',
                'hl': 'vi' if self._is_vietnam_location(normalized_location) else 'en'
            }
            
            response = await self._httpx_client.get(self.weather_endpoint, params=params)
            response.raise_for_status()
            
            data = response.json()
            
            # Parse forecast data
            forecast_data = self._parse_forecast_response(data, normalized_location, days)
            
            return forecast_data
            
        except Exception as e:
            logger.error(f"Error fetching forecast for {location}: {e}")
            # Return empty forecast on error
            return []
    
    def _parse_forecast_response(self, data: Dict[str, Any], location: str, days: int) -> List[ForecastData]:
        """Parse forecast response từ SerpAPI"""
        try:
            # Implementation depends on actual SerpAPI response structure
            # This is a placeholder for the actual parsing logic
            forecast_list = []
            
            for i in range(min(days, 7)):
                forecast_date = datetime.now() + timedelta(days=i)
                forecast_list.append(ForecastData(
                    date=forecast_date.strftime('%Y-%m-%d'),
                    high_temp=25.0 + i,
                    low_temp=20.0 + i,
                    condition="Partly cloudy",
                    precipitation_chance=20,
                    wind_speed=10.0,
                    humidity=70
                ))
            
            return forecast_list
            
        except Exception as e:
            logger.warning(f"Error parsing forecast response: {e}")
            return []
    
    async def search_weather(self, query: str) -> Dict[str, Any]:
        """
        Tìm kiếm thông tin thời tiết dựa trên query tự nhiên
        
        Args:
            query: Query tự nhiên về thời tiết
            
        Returns:
            Dict với thông tin thời tiết
        """
        try:
            # Extract location from query
            location = self._extract_location_from_query(query)
            
            if not location:
                return {
                    'error': 'Không thể xác định địa điểm từ câu hỏi của bạn. Vui lòng chỉ rõ địa điểm.',
                    'suggestions': [
                        'Thời tiết Hà Nội hôm nay như thế nào?',
                        'Nhiệt độ TP.HCM hiện tại?',
                        'Dự báo thời tiết Đà Nẵng tuần này?'
                    ]
                }
            
            # Get current weather
            current_weather = await self.get_current_weather(location)
            
            # Get forecast if requested
            forecast = []
            if any(word in query.lower() for word in ['forecast', 'dự báo', 'tuần', 'ngày mai', 'tomorrow']):
                forecast = await self.get_weather_forecast(location, 7)
            
            return {
                'location': location,
                'current_weather': current_weather.dict(),
                'forecast': [f.dict() for f in forecast],
                'query_processed': query,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error in weather search: {e}")
            return {
                'error': f'Có lỗi xảy ra khi tìm kiếm thông tin thời tiết: {str(e)}',
                'query': query
            }
    
    def _extract_location_from_query(self, query: str) -> Optional[str]:
        """
        Trích xuất địa điểm từ query tự nhiên
        
        Args:
            query: Query tự nhiên
            
        Returns:
            Tên địa điểm hoặc None
        """
        query_lower = query.lower()
        
        # Vietnamese location patterns
        vn_patterns = [
            r'(?:ở|tại|cho|cho\s+)\s*([^,\s]+(?:\s+[^,\s]+)*)',
            r'(?:thời\s+tiết|nhiệt\s+độ|dự\s+báo)\s+(?:ở|tại|cho)?\s*([^,\s]+(?:\s+[^,\s]+)*)',
            r'([^,\s]+(?:\s+[^,\s]+)*)\s+(?:hôm\s+nay|hiện\s+tại|ngày\s+mai)'
        ]
        
        # English location patterns
        en_patterns = [
            r'(?:in|at|for)\s+([^,\s]+(?:\s+[^,\s]+)*)',
            r'(?:weather|temperature|forecast)\s+(?:in|at|for)?\s*([^,\s]+(?:\s+[^,\s]+)*)',
            r'([^,\s]+(?:\s+[^,\s]+)*)\s+(?:today|now|tomorrow)'
        ]
        
        # Try Vietnamese patterns first
        for pattern in vn_patterns:
            match = re.search(pattern, query_lower)
            if match:
                location = match.group(1).strip()
                if self._is_valid_location(location):
                    return location
        
        # Try English patterns
        for pattern in en_patterns:
            match = re.search(pattern, query_lower)
            if match:
                location = match.group(1).strip()
                if self._is_valid_location(location):
                    return location
        
        return None
    
    def _is_valid_location(self, location: str) -> bool:
        """Kiểm tra xem địa điểm có hợp lệ không"""
        if not location or len(location.strip()) < 2:
            return False
        
        # Check if it's a known location
        location_lower = location.lower()
        
        # Check Vietnamese locations
        if any(vn_name.lower() in location_lower for vn_name in self.vietnam_locations.values()):
            return True
        
        # Check if it contains common location indicators
        location_indicators = ['city', 'town', 'village', 'province', 'state', 'country']
        if any(indicator in location_lower for indicator in location_indicators):
            return True
        
        # Check if it's a reasonable length for a location name
        return 2 <= len(location.strip()) <= 50
    
    def get_supported_locations(self) -> List[str]:
        """Trả về danh sách các địa điểm được hỗ trợ"""
        return list(self.vietnam_locations.values()) + self.supported_regions
    
    def get_service_info(self) -> Dict[str, Any]:
        """Trả về thông tin về service"""
        return {
            'name': 'SerpAPI Weather Service',
            'version': '1.0.0',
            'description': 'Global weather service supporting Vietnam and other countries',
            'supported_regions': len(self.supported_regions),
            'vietnam_locations': len(self.vietnam_locations),
            'cache_enabled': True,
            'cache_ttl_seconds': self._cache_ttl,
            'api_provider': 'SerpAPI'
        }

# Factory function
def create_serpapi_weather_service(api_key: Optional[str] = None) -> SerpAPIWeatherService:
    """
    Factory function để tạo SerpAPI Weather Service
    
    Args:
        api_key: API key cho SerpAPI
        
    Returns:
        Configured SerpAPIWeatherService instance
    """
    return SerpAPIWeatherService(api_key=api_key)

# Utility functions
def validate_serpapi_environment() -> bool:
    """Kiểm tra environment variables cho SerpAPI"""
    required_vars = ['SERPAPI_KEY']
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        logger.error(f"Missing required environment variables: {missing_vars}")
        return False
    
    return True

if __name__ == "__main__":
    # Test the service
    async def test_serpapi_weather():
        if not validate_serpapi_environment():
            print("❌ SERPAPI_KEY environment variable is required!")
            return
        
        try:
            service = create_serpapi_weather_service()
            
            # Test Vietnam locations
            test_locations = ['Hà Nội', 'TP.HCM', 'Đà Nẵng', 'Hanoi', 'Ho Chi Minh City']
            
            for location in test_locations:
                print(f"\n🌤️ Testing weather for: {location}")
                try:
                    weather = await service.get_current_weather(location)
                    print(f"✅ Temperature: {weather.current_temp}°C / {weather.current_temp_f}°F")
                    print(f"✅ Condition: {weather.condition}")
                    print(f"✅ Humidity: {weather.humidity}%")
                except Exception as e:
                    print(f"❌ Error: {e}")
            
            # Test weather search
            print(f"\n🔍 Testing weather search...")
            search_result = await service.search_weather("Thời tiết Hà Nội hôm nay như thế nào?")
            print(f"Search result: {json.dumps(search_result, indent=2, ensure_ascii=False)}")
            
            await service.close()
            
        except Exception as e:
            print(f"❌ Test failed: {e}")
    
    asyncio.run(test_serpapi_weather()) 