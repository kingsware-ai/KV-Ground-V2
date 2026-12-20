import json
import os
from typing import Any, List, Dict
import httpx
from time import sleep
import logging
from PIL import Image

logger = logging.getLogger(__name__)

def call_llm(
        endpoint_url: str, 
        api_key: str,
        served_model_name: str,
        messages: List[Dict[str, Any]], 
        payload_kwargs: Dict[str, Any],
        retry_limit: int,
        sleep_between_retries: float,
        timeout: float) -> Dict[str, Any]:
    """
    Call the OpenAI compatible API endpoint with the given messages and return the result text.
    Considering timeout and retry mechanism for robustness.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload_kwargs = payload_kwargs or {}
    payload = {
        "messages": messages,
        **payload_kwargs,
        "model": served_model_name, # last, so payload_kwargs cannot override it
    }
    payload = {k:v for k,v in payload.items() if v is not None}

    for attempt in range(retry_limit):
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(endpoint_url, headers=headers, json=payload)
            response.raise_for_status()
            return response.json()
        except (httpx.RequestError, httpx.HTTPStatusError) as e:
            # 4xx (bad request, prompt too long, ...) won't succeed on retry; 408/429 are transient
            if isinstance(e, httpx.HTTPStatusError) and 400 <= e.response.status_code < 500 \
                    and e.response.status_code not in (408, 429):
                raise RuntimeError(f"API call failed with non-retryable {e.response.status_code}: {e.response.text}") from e
            if attempt == retry_limit - 1:
                raise RuntimeError(f"Failed to call API after {retry_limit} attempts") from e

            sleep_time = sleep_between_retries * (2 ** attempt)
            logger.warning(f"Attempt {attempt + 1} failed with error: {e}. Sleep {sleep_time} seconds and retry...")
            sleep(sleep_time)



_SYSTEM_MESSAGE_TEXT="""
You are a helpful assistant. The user will give you an instruction, and you MUST left click on the corresponding UI element via tool call. If you are not sure about where to click, guess a most likely one.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse to interact with a computer.\n* The screen's resolution is 1000x1000.\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. \n* You can only use the left_click action to interact with the computer.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:\n* `left_click`: Click the left mouse button with coordinate (x, y).", "enum": ["left_click"], "type": "string"}, "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=left_click`.", "type": "array"}, "required": ["action"], "type": "object"}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
""".strip()

def get_qwen3_5_prompt_msg(image: str|Image.Image, instruction):
    if not isinstance(image, (str, Image.Image)):
        raise ValueError("image must be a path str or PIL Image")
    if isinstance(image, str) and not os.path.exists(image):
        raise ValueError("image path does not exist")
    
    # read image bytes and encode to base64
    image_bytes = None
    if isinstance(image, str):
        with open(image, "rb") as f:
            image_bytes = f.read()
    else:
        from io import BytesIO
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()

    import base64
    image_base64 = base64.b64encode(image_bytes).decode("utf-8")
    
    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": _SYSTEM_MESSAGE_TEXT
                }
            ]
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64," + image_base64
                    }
                },
                {
                    "type": "text",
                    "text": instruction
                }
            ]
        }
    ]

class Qwen3_5_VLLM_OAI_Model():
    def __init__(self, 
        endpoint_url: str, 
        api_key: str = "EMPTY", 
        served_model_name: str = None, 
        generation_kwargs: Dict[str, Any] = None,
        retry_limit: int = 5, 
        sleep_between_retries: float = 5.0, 
        timeout: float = 60.0,
        ):
        if not endpoint_url:
            raise ValueError("endpoint_url is required for Qwen3_5_VLLM_OAI_Model")
        self.endpoint_url = endpoint_url
        self.api_key = api_key
        self.served_model_name = served_model_name
        self.retry_limit = retry_limit
        self.sleep_between_retries = sleep_between_retries
        self.timeout = timeout
        # Default to greedy decoding to match the other models; CLI kwargs override
        self.generation_kwargs = {"temperature": 0, **(generation_kwargs or {})}

    def set_generation_config(self, **kwargs):
        print(f"set_generation_config is not implemented for Qwen3_5_VLLM_OAI_Model, its generation args are set in generation_kwargs in class ctor")
        pass
    
    def ground_only_positive(self, instruction, image):
        result_dict = {
            "result": "positive",
            "format": "x1y1x2y2",
            "raw_response": None,
            "bbox": None,
            "point": None
        }

        messages = get_qwen3_5_prompt_msg(image, instruction)
        try:
            result = call_llm(
                endpoint_url=self.endpoint_url,
                api_key=self.api_key,
                served_model_name=self.served_model_name,
                messages=messages,
                retry_limit=self.retry_limit,
                sleep_between_retries=self.sleep_between_retries,
                timeout=self.timeout,
                payload_kwargs=self.generation_kwargs
            )
        except Exception as e:
            # Score the sample as a miss instead of aborting the whole eval run
            print(f"Error calling LLM: {e}")
            result_dict["raw_response"] = f"ERROR calling LLM: {e}"
            return result_dict

        try:
            response = result['choices'][0]['message']['content'].strip()
        except Exception as e:
            print(f"Error parsing response: {e}")
            result_dict["raw_response"] = f"ERROR parsing response: {e}; raw result: {result}"
            return result_dict

        result_dict["raw_response"] = response

        # Parse action and visualize
        try:
            action = json.loads(response.split('<tool_call>\n')[-1].split('\n</tool_call>')[-2])
            coordinates = action['arguments']['coordinate']
            if len(coordinates) == 2:
                point_x, point_y = coordinates
            elif len(coordinates) == 4:
                x1, y1, x2, y2 = coordinates
                point_x = (x1 + x2) / 2
                point_y = (y1 + y2) / 2
            else:
                raise ValueError("Wrong output format")
            result_dict["point"] = [point_x / 1000, point_y / 1000]  # Normalize predicted coordinates. Qwen3-VL uses relative coordinates in range [0, 1000]
        except (IndexError, KeyError, TypeError, ValueError) as e:
            pass
        
        return result_dict


    def ground_allow_negative(self, instruction, image):
        raise NotImplementedError()
