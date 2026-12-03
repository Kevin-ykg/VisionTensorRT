using System.IO;

namespace VisionWpf;

/// <summary>成对导出媒体和 JSON。先复制到目标目录的临时文件，再替换；可恢复常规 I/O 失败。</summary>
internal static class ResultFileExport
{
    /// <summary>两份新文件先完整写到目标目录，再备份/替换旧文件；第二份失败会恢复第一份，断电不属于跨文件事务保证。</summary>
    public static void CopyPair(string media, string json, string destination, bool overwrite)
    {
        string[] targets = [destination, destination + ".json"];
        string suffix = "." + Guid.NewGuid().ToString("N");
        string[] staged = targets.Select(p => p + suffix + ".tmp").ToArray();
        string[] backups = targets.Select(p => p + suffix + ".bak").ToArray();
        bool[] replaced = [false, false];
        bool committed = false;
        try
        {
            // 两个旧文件都必须可替换；未经界面确认时不覆盖任何已有结果。
            foreach (string path in targets)
            {
                if (Directory.Exists(path))
                    throw new IOException("目标文件名已被文件夹占用：" + path);
                if (!overwrite && File.Exists(path))
                    throw new IOException("结果文件已存在：" + path);
            }

            File.Copy(media, staged[0]);
            File.Copy(json, staged[1]);
            for (int i = 0; i < 2; i++)
            {
                if (File.Exists(targets[i]))
                {
                    if (!overwrite)
                        throw new IOException("保存过程中目标文件已被创建：" + targets[i]);
                    File.Move(targets[i], backups[i]);
                }

                File.Move(staged[i], targets[i]);
                replaced[i] = true;
            }

            committed = true;
        }
        catch (Exception failure)
        {
            try
            {
                for (int i = 1; i >= 0; i--)
                {
                    if (replaced[i])
                        File.Delete(targets[i]);
                    if (File.Exists(backups[i]))
                        File.Move(backups[i], targets[i]);
                }
            }
            catch (Exception rollback)
            {
                // 文件被外部锁住时保留备份，并明确告知恢复位置。
                throw new IOException(
                    "保存失败且无法完全恢复旧文件；请检查备份：" + string.Join("、", backups),
                    new AggregateException(failure, rollback));
            }

            throw;
        }
        finally
        {
            foreach (string path in staged.Concat(committed ? backups : []))
                try
                {
                    File.Delete(path);
                }
                catch (IOException)
                {
                }
                catch (UnauthorizedAccessException)
                {
                }
        }
    }
}
