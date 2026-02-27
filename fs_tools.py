"""File system tools for reading, writing, and searching files."""

import os
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional


def read_file(filepath: str) -> Dict:
    """
    Read resume files (PDF, TXT, DOCX) and extract text content.
    
    Args:
        filepath: Path to the file to read
        
    Returns:
        Dict with 'success', 'content', 'metadata', and optional 'error'
    """
    try:
        path = Path(filepath)
        
        if not path.exists():
            return {
                'success': False,
                'error': f'File not found: {filepath}'
            }
        
        extension = path.suffix.lower()
        content = ''
        
        if extension == '.txt':
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
        
        elif extension == '.pdf':
            try:
                import PyPDF2
                with open(path, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    content = '\n'.join(page.extract_text() for page in reader.pages)
            except ImportError:
                return {
                    'success': False,
                    'error': 'PyPDF2 library required for PDF files. Install with: pip install PyPDF2'
                }
        
        elif extension == '.docx':
            try:
                import docx
                doc = docx.Document(path)
                content = '\n'.join(paragraph.text for paragraph in doc.paragraphs)
            except ImportError:
                return {
                    'success': False,
                    'error': 'python-docx library required for DOCX files. Install with: pip install python-docx'
                }
        
        else:
            return {
                'success': False,
                'error': f'Unsupported file format: {extension}'
            }
        
        metadata = {
            'filename': path.name,
            'size': path.stat().st_size,
            'modified': datetime.fromtimestamp(path.stat().st_mtime).isoformat(),
            'extension': extension
        }
        
        return {
            'success': True,
            'content': content,
            'metadata': metadata
        }
    
    except Exception as e:
        return {
            'success': False,
            'error': f'Error reading file: {str(e)}'
        }


def list_files(directory: str, extension: str = None) -> List[Dict]:
    """
    List all files in a directory with optional extension filter.
    
    Args:
        directory: Path to directory
        extension: Optional file extension filter (e.g., '.pdf', '.txt')
        
    Returns:
        List of dicts with file metadata
    """
    try:
        path = Path(directory)
        
        if not path.exists():
            return [{'error': f'Directory not found: {directory}'}]
        
        if not path.is_dir():
            return [{'error': f'Not a directory: {directory}'}]
        
        files = []
        for item in path.iterdir():
            if item.is_file():
                if extension is None or item.suffix.lower() == extension.lower():
                    files.append({
                        'name': item.name,
                        'path': str(item),
                        'size': item.stat().st_size,
                        'modified': datetime.fromtimestamp(item.stat().st_mtime).isoformat(),
                        'extension': item.suffix
                    })
        
        return files
    
    except Exception as e:
        return [{'error': f'Error listing files: {str(e)}'}]


def write_file(filepath: str, content: str) -> Dict:
    """
    Write content to file, creating directories if needed.
    
    Args:
        filepath: Path to file to write
        content: Content to write
        
    Returns:
        Dict with 'success' and optional 'error' or 'message'
    """
    try:
        path = Path(filepath)
        
        # Create parent directories if they don't exist
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        return {
            'success': True,
            'message': f'Successfully wrote to {filepath}',
            'bytes_written': len(content.encode('utf-8'))
        }
    
    except Exception as e:
        return {
            'success': False,
            'error': f'Error writing file: {str(e)}'
        }


def search_in_file(filepath: str, keyword: str) -> Dict:
    """
    Search for keywords in file content with context.
    
    Args:
        filepath: Path to file to search
        keyword: Keyword to search for (case-insensitive)
        
    Returns:
        Dict with 'success', 'matches', and optional 'error'
    """
    try:
        # Read the file first
        result = read_file(filepath)
        
        if not result['success']:
            return result
        
        content = result['content']
        keyword_lower = keyword.lower()
        matches = []
        
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if keyword_lower in line.lower():
                # Get context: previous line, current line, next line
                context_start = max(0, i - 1)
                context_end = min(len(lines), i + 2)
                context = '\n'.join(lines[context_start:context_end])
                
                matches.append({
                    'line_number': i + 1,
                    'line': line.strip(),
                    'context': context
                })
        
        return {
            'success': True,
            'keyword': keyword,
            'matches': matches,
            'total_matches': len(matches),
            'file': filepath
        }
    
    except Exception as e:
        return {
            'success': False,
            'error': f'Error searching file: {str(e)}'
        }
