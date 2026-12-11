"""Chat template handling for instruction tuning."""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Union


class ChatTemplate(str, Enum):
    """Supported chat templates."""
    CHATML = "chatml"
    LLAMA2 = "llama2"
    LLAMA3 = "llama3"
    ALPACA = "alpaca"
    VICUNA = "vicuna"
    ZEPHYR = "zephyr"
    CUSTOM = "custom"


@dataclass
class ChatMessage:
    """A single chat message."""
    role: str  # user, assistant, system
    content: str

    def to_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


class ChatTemplateFormatter:
    """
    Formats conversations according to chat templates.

    Supports multiple formats and can be extended with custom templates.
    """

    # Default templates
    TEMPLATES = {
        ChatTemplate.CHATML: {
            "system": "<|system|>\n{content}<|endoftext|>",
            "user": "<|user|>\n{content}<|endoftext|>",
            "assistant": "<|assistant|>\n{content}<|endoftext|>",
            "assistant_prefix": "<|assistant|>\n",
        },
        ChatTemplate.LLAMA2: {
            "system": "<<SYS>>\n{content}\n<</SYS>>\n\n",
            "user": "[INST] {content} [/INST]",
            "assistant": " {content} </s>",
            "assistant_prefix": " ",
        },
        ChatTemplate.LLAMA3: {
            "system": "<|start_header_id|>system<|end_header_id|>\n\n{content}<|eot_id|>",
            "user": "<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>",
            "assistant": "<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>",
            "assistant_prefix": "<|start_header_id|>assistant<|end_header_id|>\n\n",
        },
        ChatTemplate.ALPACA: {
            "system": "{content}\n\n",
            "user": "### Instruction:\n{content}\n\n### Response:\n",
            "assistant": "{content}\n\n",
            "assistant_prefix": "",
        },
        ChatTemplate.VICUNA: {
            "system": "{content} ",
            "user": "USER: {content} ",
            "assistant": "ASSISTANT: {content}</s>",
            "assistant_prefix": "ASSISTANT: ",
        },
        ChatTemplate.ZEPHYR: {
            "system": "<|system|>\n{content}</s>",
            "user": "<|user|>\n{content}</s>",
            "assistant": "<|assistant|>\n{content}</s>",
            "assistant_prefix": "<|assistant|>\n",
        },
    }

    def __init__(
        self,
        template: Union[ChatTemplate, str] = ChatTemplate.CHATML,
        custom_template: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize formatter.

        Args:
            template: Chat template to use
            custom_template: Custom template dict (overrides default)
        """
        resolved_template = ChatTemplate(template) if isinstance(template, str) else template
        self.template_name = resolved_template
        self.template = custom_template or self.TEMPLATES.get(
            resolved_template, self.TEMPLATES[ChatTemplate.CHATML]
        )

    def format_message(self, role: str, content: str) -> str:
        """Format a single message."""
        template_key = role.lower()
        if template_key in self.template:
            return self.template[template_key].format(content=content)
        # Fallback
        return f"{role}: {content}\n"

    def format_conversation(
        self,
        messages: List[ChatMessage],
        add_generation_prompt: bool = False,
    ) -> str:
        """
        Format a full conversation.

        Args:
            messages: List of ChatMessage objects
            add_generation_prompt: Whether to add assistant prefix for generation

        Returns:
            Formatted conversation string
        """
        parts = []

        for msg in messages:
            parts.append(self.format_message(msg.role, msg.content))

        if add_generation_prompt:
            parts.append(self.template.get("assistant_prefix", ""))

        return "".join(parts)

    def format_for_training(
        self,
        messages: List[ChatMessage],
        mask_user: bool = True,
    ) -> tuple[str, List[bool]]:
        """
        Format conversation for training with loss masking.

        Args:
            messages: List of ChatMessage objects
            mask_user: Whether to mask user messages from loss

        Returns:
            Tuple of (formatted_text, loss_mask_per_token)
            loss_mask is True for tokens that should contribute to loss
        """
        # This is a simplified version - in practice, you'd tokenize first
        # then create masks based on token spans
        text = self.format_conversation(messages)
        return text, []

    def parse_conversation(self, text: str) -> List[ChatMessage]:
        """Parse formatted text back into messages (best effort)."""
        # This is template-specific and complex
        # For now, return empty list
        return []


def apply_chat_template(
    messages: List[Dict[str, str]],
    template: Union[ChatTemplate, str] = ChatTemplate.CHATML,
    add_generation_prompt: bool = False,
    custom_template: Optional[Dict[str, str]] = None,
) -> str:
    """
    Apply chat template to messages.

    Args:
        messages: List of {"role": "...", "content": "..."} dicts
        template: Chat template to use
        add_generation_prompt: Add assistant prefix for generation
        custom_template: Custom template dict

    Returns:
        Formatted string
    """
    formatter = ChatTemplateFormatter(template, custom_template)
    chat_messages = [ChatMessage(role=m["role"], content=m["content"]) for m in messages]
    return formatter.format_conversation(chat_messages, add_generation_prompt)


def create_training_examples(
    conversations: List[List[Dict[str, str]]],
    template: ChatTemplate = ChatTemplate.CHATML,
    max_length: int = 2048,
    tokenizer=None,
) -> List[Dict[str, Any]]:
    """
    Create training examples from conversations.

    Args:
        conversations: List of conversations (each is list of message dicts)
        template: Chat template to use
        max_length: Maximum sequence length
        tokenizer: Optional tokenizer for length checking

    Returns:
        List of training examples with text and metadata
    """
    formatter = ChatTemplateFormatter(template)
    examples = []

    for conv in conversations:
        messages = [ChatMessage(role=m["role"], content=m["content"]) for m in conv]
        text = formatter.format_conversation(messages)

        # Truncate if needed
        if tokenizer:
            tokens = tokenizer.encode(text, add_special_tokens=False)
            if len(tokens) > max_length:
                # Truncate from the beginning (keep recent context)
                tokens = tokens[-max_length:]
                text = tokenizer.decode(tokens)

        examples.append({
            "text": text,
            "num_messages": len(messages),
            "template": template.value,
        })

    return examples


# Default special tokens for different templates
TEMPLATE_SPECIAL_TOKENS = {
    ChatTemplate.CHATML: {
        "pad_token": "<|pad|>",
        "eos_token": "<|endoftext|>",
        "bos_token": "<|endoftext|>",
        "user_token": "<|user|>",
        "assistant_token": "<|assistant|>",
        "system_token": "<|system|>",
    },
    ChatTemplate.LLAMA2: {
        "pad_token": "<pad>",
        "eos_token": "</s>",
        "bos_token": "<s>",
        "user_token": "[INST]",
        "assistant_token": "[/INST]",
    },
    ChatTemplate.LLAMA3: {
        "pad_token": "<|pad|>",
        "eos_token": "<|eot_id|>",
        "bos_token": "<|begin_of_text|>",
    },
}
