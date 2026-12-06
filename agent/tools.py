import ast
import operator
from typing import Any, Dict

# 严格白名单：仅允许基础算术运算符与安全数学函数
_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}

_ALLOWED_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
}


def _safe_eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("除数不能为零")
        return float(_ALLOWED_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        return float(_ALLOWED_UNARY_OPS[type(node.op)](_safe_eval_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func_name = node.func.id
        if func_name not in _ALLOWED_FUNCS:
            raise ValueError(f"禁止调用未授权函数: {func_name}")
        args = [_safe_eval_node(arg) for arg in node.args]
        if func_name == "sum":
            return float(sum(args))
        return float(_ALLOWED_FUNCS[func_name](*args))
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_safe_eval_node(elt) for elt in node.elts]  # type: ignore
    raise ValueError(f"检测到非法 AST 节点: {type(node).__name__}")


def safe_calculate(expression: str) -> Dict[str, Any]:
    """
    AST 白名单安全计算器，严禁裸 eval。
    支持四则运算、同比变化率 YoY、占比及 round/sum/abs 等基础统计。
    """
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval_node(tree)
        return {
            "status": "ok",
            "expression": expression,
            "result": round(result, 6),
        }
    except Exception as e:
        return {
            "status": "error",
            "expression": expression,
            "error": str(e),
        }


# OpenAI Tool Calling 标准 Schema 定义
CALCULATOR_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "safe_calculate",
        "description": (
            "安全 Python 数学计算沙箱。严禁心算！所有同比变化率 YoY（如 '(120-100)/100*100'）、"
            "占比、减排率、求和与四则运算必须调用本工具完成精确核算。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "合法的数学表达式，如 '(4520.5 - 4890.0) / 4890.0 * 100'",
                }
            },
            "required": ["expression"],
        },
    },
}