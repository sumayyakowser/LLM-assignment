"""LLM-powered file assistant with tool integration."""

import os
import json

from dotenv import load_dotenv

load_dotenv()

from typing import List, Dict, Any
from fs_tools import read_file, list_files, write_file, search_in_file


# Tool definitions for LLM function calling
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read and extract text content from resume files (PDF, TXT, DOCX)",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "Path to the file to read"
                    }
                },
                "required": ["filepath"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all files in a directory with optional extension filter",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Path to the directory"
                    },
                    "extension": {
                        "type": "string",
                        "description": "Optional file extension filter (e.g., '.pdf', '.txt')"
                    }
                },
                "required": ["directory"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file, creating directories if needed",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "Path to the file to write"
                    },
                    "content": {
                        "type": "string",
                        "description": "Content to write to the file"
                    }
                },
                "required": ["filepath", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_in_file",
            "description": "Search for keywords in a file with context (case-insensitive)",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {
                        "type": "string",
                        "description": "Path to the file to search"
                    },
                    "keyword": {
                        "type": "string",
                        "description": "Keyword to search for"
                    }
                },
                "required": ["filepath", "keyword"]
            }
        }
    }
]


# Map function names to actual functions
FUNCTION_MAP = {
    "read_file": read_file,
    "list_files": list_files,
    "write_file": write_file,
    "search_in_file": search_in_file
}


class LLMFileAssistant:
    """LLM-powered assistant for file operations."""
    
    def __init__(self, provider: str = "openai", api_key: str = None, model: str = None):
        """
        Initialize the assistant with an LLM provider.
        
        Args:
            provider: LLM provider ('mock', 'openai', or 'anthropic')
            api_key: API key for the provider (or set via environment variable)
            model: Model name to use (optional, sensible defaults are applied)
        """
        self.provider = provider.lower()
        self.conversation_history = []

        # Mock mode never needs an API key or a model, so short-circuit here.
        if self.provider == "mock":
            self.client = None
            self.api_key = None
            self.model = None
            return

        self.api_key = api_key or os.getenv(
            "OPENAI_API_KEY" if self.provider == "openai" else "ANTHROPIC_API_KEY"
        )

        if not self.api_key:
            raise ValueError(f"API key required. Set {self.provider.upper()}_API_KEY environment variable.")

        if self.provider == "openai":
            import openai
            self.client = openai.OpenAI(api_key=self.api_key)
            self.model = model or "gpt-4o-mini"
        elif self.provider == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic(api_key=self.api_key)
            self.model = model or "claude-sonnet-4-6"
        else:
            raise ValueError(
                "Provider must be 'mock', 'openai', or 'anthropic'"
            )
    
    def execute_function(self, function_name: str, arguments: Dict[str, Any]) -> Any:
        """Execute a tool function and return the result."""
        if function_name not in FUNCTION_MAP:
            return {"error": f"Unknown function: {function_name}"}
        
        func = FUNCTION_MAP[function_name]
        try:
            result = func(**arguments)
            return result
        except Exception as e:
            return {"error": f"Error executing {function_name}: {str(e)}"}
    
    def chat_openai(self, user_message: str) -> str:
        """Handle conversation with OpenAI."""
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.conversation_history,
            tools=TOOLS,
            tool_choice="auto"
        )
        
        message = response.choices[0].message
        
        # Handle tool calls
        if message.tool_calls:
            self.conversation_history.append(message)
            
            for tool_call in message.tool_calls:
                function_name = tool_call.function.name
                arguments = json.loads(tool_call.function.arguments)
                
                print(f"\n🔧 Calling: {function_name}({arguments})")
                
                result = self.execute_function(function_name, arguments)
                
                self.conversation_history.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result)
                })
            
            # Get final response after tool execution
            final_response = self.client.chat.completions.create(
                model=self.model,
                messages=self.conversation_history
            )
            
            final_message = final_response.choices[0].message.content
            self.conversation_history.append({
                "role": "assistant",
                "content": final_message
            })
            
            return final_message
        
        # No tool calls, just return the response
        self.conversation_history.append({
            "role": "assistant",
            "content": message.content
        })
        
        return message.content
    
    def chat_anthropic(self, user_message: str) -> str:
        """Handle conversation with Anthropic Claude."""
        # Convert tools to Anthropic format
        anthropic_tools = [
            {
                "name": tool["function"]["name"],
                "description": tool["function"]["description"],
                "input_schema": tool["function"]["parameters"]
            }
            for tool in TOOLS
        ]
        
        # Build messages (exclude system messages)
        messages = [msg for msg in self.conversation_history if msg["role"] != "system"]
        messages.append({"role": "user", "content": user_message})
        
        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            tools=anthropic_tools,
            messages=messages
        )
        
        # Handle tool use
        if response.stop_reason == "tool_use":
            # Add assistant response to history
            messages.append({
                "role": "assistant",
                "content": response.content
            })
            
            # Execute tools
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print(f"\n🔧 Calling: {block.name}({block.input})")
                    
                    result = self.execute_function(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result)
                    })
            
            # Send tool results back
            messages.append({
                "role": "user",
                "content": tool_results
            })
            
            # Get final response
            final_response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                tools=anthropic_tools,
                messages=messages
            )
            
            final_text = "".join(
                block.text for block in final_response.content 
                if hasattr(block, "text")
            )
            
            self.conversation_history = messages
            self.conversation_history.append({
                "role": "assistant",
                "content": final_text
            })
            
            return final_text
        
        # No tool use
        response_text = "".join(
            block.text for block in response.content 
            if hasattr(block, "text")
        )
        
        self.conversation_history = messages
        self.conversation_history.append({
            "role": "assistant",
            "content": response_text
        })
        
        return response_text
    
    def chat(self, user_message: str) -> str:
        """
        Send a message to the assistant and get a response.
        
        Args:
            user_message: User's query
            
        Returns:
            Assistant's response
        """
        if self.provider == "mock":
            return self.chat_mock(user_message)
        elif self.provider == "openai":
            return self.chat_openai(user_message)
        else:
            return self.chat_anthropic(user_message)
    
    def reset(self):
        """Reset conversation history."""
        self.conversation_history = []

    def chat_mock(self, user_message: str) -> str:
        """
        Offline mock assistant that simulates LLM tool calling.
        """
        query = user_message.lower()

        # List resumes
        if "read all resumes" in query or (
            "list" in query and "resume" in query
        ):

            files = list_files("resumes")

            if not files:
                return "No resume files found."

            response = "Found these resumes:\n\n"

            for file in files:
                response += f"- {file['name']}\n"

            return response

        # Read one resume
        if "read" in query:

            files = list_files("resumes")

            for file in files:

                if file["name"].lower() in query:

                    result = read_file(
                        f"resumes/{file['name']}"
                    )

                    if result["success"]:
                        return result["content"]

                    return result["error"]

            return "Resume not found."

        # Search Python
        if "python" in query:

            files = list_files("resumes")

            matched = []

            for file in files:

                result = search_in_file(
                    f"resumes/{file['name']}",
                    "Python"
                )

                if (
                    result["success"]
                    and result["total_matches"] > 0
                ):
                    matched.append(file["name"])

            if matched:

                return (
                    "Resumes mentioning Python:\n\n"
                    + "\n".join(matched)
                )

            return "No resumes mention Python."

        # Create summary
        if "summary" in query:

            files = list_files("resumes")

            if not files:
                return "No resumes found."

            filename = files[0]["name"]

            result = read_file(f"resumes/{filename}")

            if not result["success"]:
                return result["error"]

            content = result["content"][:600]

            summary = (
                f"Summary of {filename}\n\n"
                + content
            )

            output = f"output/{filename}_summary.txt"

            write_file(output, summary)

            return (
                f"Summary created successfully.\n"
                f"Saved to {output}"
            )

        return (
            "Mock assistant could not understand your request."
        )

def main():
    """Example usage of the LLM File Assistant."""
    import sys
    
    # Choose provider (default to OpenAI)
    # provider = os.getenv("LLM_PROVIDER", "openai")
    provider = os.getenv("LLM_PROVIDER", "mock")
    
    if provider == "mock":
        print("Running in Offline Mock Mode (No API Key Required)")
        print("=" * 50)
    
    try:
        assistant = LLMFileAssistant(provider=provider)
    except ValueError as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
    
    # Example queries
    example_queries = [
        "Read all resumes in the resumes folder",
        "Find resumes mentioning Python experience",
        "Create a summary file for resume_john_doe.pdf"
    ]
    
    print("\nExample queries you can try:")
    for i, query in enumerate(example_queries, 1):
        print(f"  {i}. {query}")
    
    print("\n" + "=" * 50)
    print("Type 'quit' to exit, 'reset' to clear history\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == "quit":
                print("Goodbye!")
                break
            
            if user_input.lower() == "reset":
                assistant.reset()
                print("🔄 Conversation history cleared.")
                continue
            
            response = assistant.chat(user_input)
            print(f"\n🤖 Assistant: {response}\n")
        
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()