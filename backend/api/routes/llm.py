from fastapi import APIRouter, Depends, HTTPException
from services.llm.service import LLMService, get_llm_service
from services.llm.config import get_llm_config
import httpx

router = APIRouter(prefix="/llm")


@router.post("/validate-key")
async def validate_openrouter_key():
    """
    Test OpenRouter API key by making a simple request to their API
    """

    config = get_llm_config()
    if not config.OPENROUTER_API_KEY:
        raise HTTPException(status_code=400, detail="No OpenRouter API key found")

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                "https://openrouter.ai/api/v1/models",
                headers={
                    "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
                    "HTTP-Referer": "http://localhost:8010",
                    "X-Title": "Oddoc",
                },
                timeout=10.0,
            )

            if response.status_code == 200:
                models = response.json()
                available_free_models = [
                    model["id"]
                    for model in models.get("data", [])
                    if ":free" in model["id"]
                    or model.get("pricing", {}).get("prompt", "0") == "0"
                ][:10]

                return {
                    "status": "valid",
                    "key_format": "correct",
                    "api_accessible": True,
                    "available_free_models": available_free_models,
                    "current_model": config.DEFAULT_MODEL,
                    "model_available": config.DEFAULT_MODEL
                    in [m["id"] for m in models.get("data", [])],
                }
            else:
                return {
                    "status": "invalid",
                    "error": f"HTTP {response.status_code}: {response.text}",
                    "key_format": (
                        "correct"
                        if config.OPENROUTER_API_KEY.startswith("sk-or-")
                        else "incorrect"
                    ),
                }

    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "key_format": (
                "correct"
                if config.OPENROUTER_API_KEY.startswith("sk-or-")
                else "incorrect"
            ),
        }


@router.get("/health")
async def check_llm_health(llm_service: LLMService = Depends(get_llm_service)):
    """
    Check if LLM service is properly configured and ready to use
    """
    is_ready, error_msg = llm_service.is_ready()

    if is_ready:
        return {
            "status": "healthy",
            "provider": llm_service.active_provider,
            "model": llm_service.config.DEFAULT_MODEL,
            "message": "LLM service is ready",
        }
    else:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unhealthy",
                "provider": llm_service.active_provider,
                "model": llm_service.config.DEFAULT_MODEL,
                "error": error_msg,
                "message": "LLM service is not properly configured",
            },
        )


@router.post("/test")
async def test_llm_connection(llm_service: LLMService = Depends(get_llm_service)):
    """
    Test the LLM connection with a simple prompt
    """
    is_ready, error_msg = llm_service.is_ready()
    if not is_ready:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "error",
                "error": error_msg,
                "message": "LLM service is not properly configured",
            },
        )

    try:
        test_prompt = "Say 'Hello, I am working correctly!' in a friendly way."
        response = await llm_service.generate_response(test_prompt)

        return {
            "status": "success",
            "provider": llm_service.active_provider,
            "model": llm_service.config.DEFAULT_MODEL,
            "test_response": response,
            "message": "LLM connection test successful",
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={
                "status": "error",
                "provider": llm_service.active_provider,
                "model": llm_service.config.DEFAULT_MODEL,
                "error": str(e),
                "message": "LLM connection test failed",
            },
        )
