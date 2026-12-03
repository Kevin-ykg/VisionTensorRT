using System.Windows.Input;

namespace VisionWpf;

/// <summary>命令执行期间禁用重复点击；错误由 ViewModel 的 GuardAsync 处理。</summary>
public sealed class UiCommand(Func<Task> action, Func<bool> enabled) : ICommand
{
    private bool executing;

    /// <summary>综合本命令是否执行中及 ViewModel 的业务条件，决定按钮是否可点击。</summary>
    public bool CanExecute(object? parameter) => !executing && enabled();

    /// <summary>
    /// ICommand 要求 void 入口；
    /// 在 finally 中恢复可执行状态，业务异常交给传入的 GuardAsync。
    /// </summary>
    public async void Execute(object? parameter)
    {
        if (!CanExecute(parameter))
            return;
        executing = true;
        CommandManager.InvalidateRequerySuggested();
        try
        {
            await action();
        }
        finally
        {
            executing = false;
            CommandManager.InvalidateRequerySuggested();
        }
    }

    public event EventHandler? CanExecuteChanged { add => CommandManager.RequerySuggested += value; remove => CommandManager.RequerySuggested -= value; }
}
